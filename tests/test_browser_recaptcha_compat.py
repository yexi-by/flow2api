"""reCAPTCHA loading coverage with intercepted browser requests."""

import asyncio
import json
import os
import shutil
import subprocess
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch
from urllib.parse import parse_qs, urlparse

with patch.dict(os.environ, {"DOCKER_CONTAINER": "1", "ALLOW_DOCKER_HEADED_CAPTCHA": "false"}):
    from src.services.browser_captcha import TokenBrowser
    from src.services.browser_captcha_personal import (
        BrowserCaptchaService as PersonalBrowserCaptchaService,
    )


class RecaptchaReadinessTests(unittest.IsolatedAsyncioTestCase):
    async def test_ready_page_needs_no_injection(self):
        browser = object.__new__(TokenBrowser)
        browser.token_id = 7
        browser._inject_recaptcha_script = AsyncMock()
        page = SimpleNamespace(evaluate=AsyncMock(return_value=True))
        self.assertTrue(await browser._wait_for_enterprise_ready(
            page, "site-key", "https://www.google.com", "https://www.recaptcha.net"
        ))
        browser._inject_recaptcha_script.assert_not_awaited()

    async def test_poll_recovers_after_navigation_error(self):
        browser = object.__new__(TokenBrowser)
        browser.token_id = 7
        page = SimpleNamespace(
            evaluate=AsyncMock(side_effect=[RuntimeError("context destroyed"), False, True]),
            is_closed=Mock(return_value=False),
            wait_for_function=AsyncMock(),
        )
        self.assertTrue(await browser._poll_enterprise_ready(page, 1000))
        page.wait_for_function.assert_not_awaited()

    async def test_poll_times_out_and_cancels_stalled_evaluation(self):
        browser = object.__new__(TokenBrowser)
        browser.token_id = 7
        cancelled = asyncio.Event()

        async def stalled_evaluate(*args):
            try:
                await asyncio.Event().wait()
            finally:
                cancelled.set()

        page = SimpleNamespace(
            evaluate=AsyncMock(side_effect=stalled_evaluate),
            is_closed=Mock(return_value=False),
        )
        result = await asyncio.wait_for(
            browser._poll_enterprise_ready(page, 10), timeout=1.0
        )
        self.assertFalse(result)
        self.assertTrue(cancelled.is_set())
        page.evaluate.assert_awaited_once()

    async def test_poll_skips_evaluation_when_budget_is_exhausted(self):
        browser = object.__new__(TokenBrowser)
        browser.token_id = 7
        page = SimpleNamespace(evaluate=AsyncMock(return_value=True))
        self.assertFalse(await browser._poll_enterprise_ready(page, 0))
        page.evaluate.assert_not_awaited()

    async def test_cancelling_poll_cancels_pending_evaluation(self):
        browser = object.__new__(TokenBrowser)
        browser.token_id = 7
        started = asyncio.Event()
        cancelled = asyncio.Event()

        async def stalled_evaluate(*args):
            started.set()
            try:
                await asyncio.Event().wait()
            finally:
                cancelled.set()

        page = SimpleNamespace(
            evaluate=AsyncMock(side_effect=stalled_evaluate),
            is_closed=Mock(return_value=False),
        )
        task = asyncio.create_task(browser._poll_enterprise_ready(page, 1000))
        try:
            await asyncio.wait_for(started.wait(), timeout=1.0)
        finally:
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task
        self.assertTrue(cancelled.is_set())

    async def test_custom_captcha_stops_when_runtime_is_not_ready(self):
        for enterprise in (False, True):
            with self.subTest(enterprise=enterprise):
                browser = object.__new__(TokenBrowser)
                browser.token_id = 7
                browser._browser_proxy_active = False
                browser._apply_browser_environment_patch = AsyncMock()
                browser._wait_for_enterprise_ready = AsyncMock(return_value=False)
                browser._capture_page_fingerprint = AsyncMock()
                page = SimpleNamespace(
                    add_init_script=AsyncMock(), on=Mock(), goto=AsyncMock(),
                    evaluate=AsyncMock(return_value="complete"), bring_to_front=AsyncMock(),
                    mouse=SimpleNamespace(move=AsyncMock(), wheel=AsyncMock()), close=AsyncMock(),
                )
                context = SimpleNamespace(new_page=AsyncMock(return_value=page))
                with patch("src.services.browser_captcha.asyncio.sleep", new=AsyncMock()):
                    result = await browser._execute_custom_captcha(
                        context, "https://captcha.invalid/", "site-key", "login", enterprise=enterprise
                    )
                self.assertIsNone(result)
                self.assertEqual(browser._wait_for_enterprise_ready.call_args.kwargs["enterprise"], enterprise)
                self.assertTrue(all("grecaptcha" not in call.args[0] for call in page.evaluate.call_args_list))
                browser._capture_page_fingerprint.assert_not_awaited()
                page.close.assert_awaited_once()

    def test_personal_bootstrap_candidate_urls_include_trustedtypes(self):
        service = object.__new__(PersonalBrowserCaptchaService)
        self.assertEqual(
            service._get_recaptcha_bootstrap_candidate_urls(
                "recaptcha/enterprise.js", website_key="site-key"
            ),
            [
                "https://www.recaptcha.net/recaptcha/enterprise.js?render=site-key&trustedtypes=true",
                "https://www.google.com/recaptcha/enterprise.js?render=site-key&trustedtypes=true",
            ],
        )
        self.assertEqual(
            service._get_recaptcha_bootstrap_candidate_urls("recaptcha/api.js"),
            [
                "https://www.recaptcha.net/recaptcha/api.js?trustedtypes=true",
                "https://www.google.com/recaptcha/api.js?trustedtypes=true",
            ],
        )

    async def test_personal_bootstrap_script_executes_under_strict_trusted_types_and_nonce(
        self,
    ):
        node_bin = shutil.which("node")
        if not node_bin:
            self.skipTest("node runtime is not available")
        service = object.__new__(PersonalBrowserCaptchaService)
        captured_js = []

        async def capture_evaluate(tab, expression, **_kwargs):
            captured_js.append(expression)
            return None

        service._tab_evaluate = capture_evaluate
        mode = await service._inject_recaptcha_bootstrap_script(
            SimpleNamespace(),
            script_path="recaptcha/enterprise.js",
            website_key="site-key",
            label="test_v8_csp",
        )
        self.assertEqual(mode, "remote")
        self.assertEqual(len(captured_js), 1)

        harness = r"""
const injectedSource = process.argv[1];
const mode = process.argv[2];

class TrustedScriptURL {
    constructor(url) { this._url = url; }
    toString() { return this._url; }
}

function runScenario(scenarioMode) {
    const appended = [];
    const removed = [];
    const policies = [];
    const existingScript = { nonce: 'flow-csp-nonce-123', src: 'https://flow.google.com/app.js' };
    const document = {
        scripts: [existingScript],
        querySelector: () => null,
        querySelectorAll: () => [],
        createElement(tag) {
            if (tag !== 'script') throw new Error('unexpected tag ' + tag);
            let rawSrc = '';
            const node = {
                tagName: 'SCRIPT',
                nonce: '',
                async: false,
                onload: null,
                onerror: null,
                get src() { return rawSrc; },
                set src(val) {
                    if (!(val instanceof TrustedScriptURL)) {
                        throw new TypeError("Failed to set the 'src' property on 'HTMLScriptElement': This document requires 'TrustedScriptURL' assignment.");
                    }
                    rawSrc = val.toString();
                },
                remove() { removed.push(rawSrc || '(unset)'); },
            };
            return node;
        },
        head: {
            appendChild(node) {
                appended.push({ src: node.src, nonce: node.nonce, async: node.async });
                if (scenarioMode === 'fallback' && appended.length === 1) {
                    node.onerror && node.onerror();
                } else {
                    node.onload && node.onload();
                }
            },
        },
    };
    const window = {
        trustedTypes: {
            createPolicy(name, rules) {
                if (scenarioMode === 'deny_policy') {
                    throw new TypeError('policy denied by CSP');
                }
                policies.push(name);
                return {
                    createScriptURL(value) {
                        return new TrustedScriptURL(rules.createScriptURL(value));
                    },
                };
            },
        },
    };
    const fn = new Function('window', 'document', 'setTimeout', 'clearTimeout', injectedSource);
    fn(window, document, () => 1, () => {});
    return {
        state: window.__flow2apiRecaptchaBootstrapState,
        appended,
        removed,
        policies,
    };
}

process.stdout.write(JSON.stringify(runScenario(mode)));
"""
        # 场景 1：严格 Trusted Types 下首节点直接通过策略与 nonce 加载成功
        res_ok = json.loads(
            subprocess.check_output(
                [node_bin, "-e", harness, captured_js[0], "ok"], text=True
            )
        )
        self.assertEqual(res_ok["state"]["status"], "loaded")
        self.assertEqual(res_ok["policies"], ["flow2api-recaptcha"])
        self.assertEqual(len(res_ok["appended"]), 1)
        self.assertEqual(res_ok["appended"][0]["nonce"], "flow-csp-nonce-123")
        self.assertIn("trustedtypes=true", res_ok["appended"][0]["src"])

        # 场景 2：主域名 recaptcha.net 失败后平滑回退 google.com，复用同一策略且保留 nonce
        res_fb = json.loads(
            subprocess.check_output(
                [node_bin, "-e", harness, captured_js[0], "fallback"], text=True
            )
        )
        self.assertEqual(res_fb["state"]["status"], "loaded")
        self.assertEqual(res_fb["policies"], ["flow2api-recaptcha"])
        self.assertEqual(
            [urlparse(item["src"]).hostname for item in res_fb["appended"]],
            ["www.recaptcha.net", "www.google.com"],
        )
        self.assertTrue(
            all(item["nonce"] == "flow-csp-nonce-123" for item in res_fb["appended"])
        )

        # 场景 3：Trusted Types 策略拒绝抛出同步 TypeError 时，不卡死在 loading 而是进入 error
        res_err = json.loads(
            subprocess.check_output(
                [node_bin, "-e", harness, captured_js[0], "deny_policy"], text=True
            )
        )
        self.assertEqual(res_err["state"]["status"], "error")
        self.assertIn("policy denied by CSP", res_err["state"]["error"])
        self.assertEqual(res_err["state"]["attempts"], 2)
        self.assertEqual(res_err["appended"], [])
        self.assertEqual(len(res_err["removed"]), 2)


class RecaptchaCspBrowserTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        from playwright.async_api import async_playwright

        self.playwright = await async_playwright().start()
        if not Path(self.playwright.chromium.executable_path).is_file():
            await self.playwright.stop()
            if os.name == "nt":
                cache = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData/Local")) / "ms-playwright"
            elif sys.platform == "darwin":
                cache = Path.home() / "Library/Caches/ms-playwright"
            else:
                cache = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "ms-playwright"
            with patch.dict(os.environ, {"PLAYWRIGHT_BROWSERS_PATH": str(cache)}):
                self.playwright = await async_playwright().start()
        self.addAsyncCleanup(self.playwright.stop)
        if not Path(self.playwright.chromium.executable_path).is_file():
            self.skipTest("Playwright Chromium is not installed")
        self.browser = await self.playwright.chromium.launch(headless=True)
        self.addAsyncCleanup(self.browser.close)
        self.solver = object.__new__(TokenBrowser)
        self.solver.token_id = 7

    async def make_page(self, *, failed_hosts=(), native_failed_script=False, enterprise=True, nested_script=False):
        page = await self.browser.new_page()
        requests = []
        primary = "https://www.google.com/recaptcha/enterprise.js?render=site-key"
        html = '<!doctype html><html><head><script nonce="captcha-test">window.loaded = true;</script>'
        if native_failed_script:
            html += f'<script nonce="captcha-test" src="{primary}"></script>'
        html += "</head><body></body></html>"

        async def route_request(route):
            parsed = urlparse(route.request.url)
            if route.request.url == "https://captcha.invalid/":
                await route.fulfill(content_type="text/html", body=html, headers={
                    "Content-Security-Policy": "require-trusted-types-for 'script'; script-src 'nonce-captcha-test'",
                })
            elif parsed.path in ("/recaptcha/enterprise.js", "/recaptcha/api.js"):
                requests.append(route.request.url)
                if parsed.hostname in failed_hosts:
                    await route.abort("failed")
                else:
                    if nested_script:
                        use_trusted_types = parse_qs(parsed.query).get("trustedtypes") == ["true"]
                        source = '"https://www.gstatic.com/recaptcha/runtime.js"'
                        if use_trusted_types:
                            source = "trustedTypes.createPolicy('recaptcha', {createScriptURL: value => value}).createScriptURL(" + source + ")"
                        body = (
                            "window.grecaptcha={enterprise:{}};"
                            "const dependency=document.createElement('script');"
                            "dependency.nonce=document.currentScript.nonce;"
                            f"dependency.src={source};"
                            "document.head.appendChild(dependency);"
                        )
                    else:
                        body = "window.grecaptcha={enterprise:{execute:()=>Promise.resolve('captcha')}}" if enterprise else (
                            "window.grecaptcha={execute:()=>Promise.resolve('captcha')}"
                        )
                    await route.fulfill(content_type="text/javascript", body=body)
            elif parsed.hostname == "www.gstatic.com" and parsed.path == "/recaptcha/runtime.js":
                requests.append(route.request.url)
                await route.fulfill(content_type="text/javascript", body="window.grecaptcha.enterprise.execute=()=>Promise.resolve('captcha')")
            else:
                await route.abort()

        await page.route("**/*", route_request)
        await page.goto("https://captcha.invalid/")
        return page, requests

    async def test_nonce_and_trusted_types_allow_injected_script(self):
        page, requests = await self.make_page()
        self.assertTrue(await self.solver._inject_recaptcha_script(
            page, "https://www.google.com/recaptcha/enterprise.js?render=site-key", timeout_ms=1000
        ))
        self.assertTrue(await self.solver._poll_enterprise_ready(page, 100))
        self.assertEqual(len(requests), 1)
        self.assertEqual(await page.locator("script[src]").evaluate("node => node.nonce"), "captcha-test")

    async def test_bootstrap_loads_dependency_under_trusted_types_csp(self):
        page, requests = await self.make_page(nested_script=True)
        errors = []
        page.on("pageerror", lambda error: errors.append(error))
        self.assertTrue(await self.solver._wait_for_enterprise_ready(
            page, "site-key", "https://www.google.com", "https://www.recaptcha.net", timeout_ms=1000
        ))
        self.assertIn("https://www.gstatic.com/recaptcha/runtime.js", requests)
        self.assertFalse(errors)

    async def test_failed_native_tag_does_not_suppress_secondary_host(self):
        page, requests = await self.make_page(failed_hosts=("www.google.com",), native_failed_script=True)
        self.assertTrue(await self.solver._wait_for_enterprise_ready(
            page, "site-key", "https://www.google.com", "https://www.recaptcha.net", timeout_ms=1000
        ))
        self.assertEqual([urlparse(url).hostname for url in requests], [
            "www.google.com", "www.google.com", "www.recaptcha.net"
        ])
        # Only the original failed native tag and the successful fallback remain.
        self.assertEqual(await page.locator("script[src]").count(), 2)

    async def test_both_hosts_failed_return_false_and_remove_owned_tags(self):
        page, requests = await self.make_page(failed_hosts=("www.google.com", "www.recaptcha.net"))
        self.assertFalse(await self.solver._wait_for_enterprise_ready(
            page, "site-key", "https://www.google.com", "https://www.recaptcha.net", timeout_ms=1000
        ))
        self.assertEqual([urlparse(url).hostname for url in requests], ["www.google.com", "www.recaptcha.net"])
        self.assertEqual(await page.locator("script[src]").count(), 0)

    async def test_standard_api_uses_its_own_readiness_and_script(self):
        page, requests = await self.make_page(enterprise=False)
        self.assertTrue(await self.solver._wait_for_enterprise_ready(
            page, "site-key", "https://www.google.com", "https://www.recaptcha.net", timeout_ms=1000,
            enterprise=False,
        ))
        self.assertEqual(urlparse(requests[0]).path, "/recaptcha/api.js")
        self.assertFalse(await page.evaluate("() => !!window.grecaptcha.enterprise"))

    async def test_script_load_timeout_removes_owned_tag(self):
        page, _ = await self.make_page()
        release = asyncio.Event()

        async def hold_request(route):
            await release.wait()
            await route.abort()

        await page.route("**/recaptcha/enterprise.js*", hold_request)
        try:
            self.assertFalse(await self.solver._inject_recaptcha_script(
                page, "https://www.google.com/recaptcha/enterprise.js?render=site-key", timeout_ms=100
            ))
            self.assertEqual(await page.locator("script[src]").count(), 0)
        finally:
            release.set()

    def _make_personal_service(self, page):
        service = object.__new__(PersonalBrowserCaptchaService)

        async def tab_evaluate(tab, expression, **_kwargs):
            return await page.evaluate(f"() => ({expression.strip()})")

        service._tab_evaluate = tab_evaluate
        return service

    async def test_personal_bootstrap_loads_nested_dependency_under_strict_csp(self):
        page, requests = await self.make_page(nested_script=True)
        errors = []
        page.on("pageerror", lambda error: errors.append(error))
        service = self._make_personal_service(page)

        mode = await service._inject_recaptcha_bootstrap_script(
            page,
            script_path="recaptcha/enterprise.js",
            website_key="site-key",
            label="test_personal_csp",
        )
        self.assertEqual(mode, "remote")
        self.assertTrue(await self.solver._poll_enterprise_ready(page, 2000))
        state = await page.evaluate("() => window.__flow2apiRecaptchaBootstrapState")
        self.assertEqual(state["status"], "loaded")
        self.assertEqual(
            requests,
            [
                "https://www.recaptcha.net/recaptcha/enterprise.js?render=site-key&trustedtypes=true",
                "https://www.gstatic.com/recaptcha/runtime.js",
            ],
        )
        self.assertEqual(
            await page.locator('script[src*="recaptcha/enterprise.js"]').evaluate(
                "node => node.nonce"
            ),
            "captcha-test",
        )
        self.assertFalse(errors)

    async def test_personal_bootstrap_falls_back_to_google_host_under_strict_csp(self):
        page, requests = await self.make_page(
            failed_hosts=("www.recaptcha.net",), nested_script=True
        )
        errors = []
        page.on("pageerror", lambda error: errors.append(error))
        service = self._make_personal_service(page)

        await service._inject_recaptcha_bootstrap_script(
            page,
            script_path="recaptcha/enterprise.js",
            website_key="site-key",
            label="test_personal_csp_fallback",
        )
        self.assertTrue(await self.solver._poll_enterprise_ready(page, 2000))
        self.assertEqual(
            [urlparse(url).hostname for url in requests],
            ["www.recaptcha.net", "www.google.com", "www.gstatic.com"],
        )
        self.assertFalse(errors)

    async def test_personal_bootstrap_catches_sync_trusted_types_error_without_hanging(
        self,
    ):
        page, _ = await self.make_page()
        await page.evaluate(
            "() => { window.trustedTypes.createPolicy = () => { throw new TypeError('policy denied'); }; }"
        )
        service = self._make_personal_service(page)

        await service._inject_recaptcha_bootstrap_script(
            page,
            script_path="recaptcha/enterprise.js",
            website_key="site-key",
            label="test_personal_sync_error",
        )
        state = await page.evaluate("() => window.__flow2apiRecaptchaBootstrapState")
        self.assertEqual(state["status"], "error")
        self.assertIn("policy denied", state["error"])
        self.assertEqual(state["attempts"], 2)
        self.assertEqual(await page.locator('script[src*="recaptcha"]').count(), 0)


if __name__ == "__main__":
    unittest.main()
