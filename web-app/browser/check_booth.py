"""Exercise the running booth in Chromium with a simulated webcam."""

import os
import unittest
from urllib.parse import urlsplit

try:
    from playwright.sync_api import expect, sync_playwright
except ImportError as exc:
    raise unittest.SkipTest("Install playwright to run the browser checks") from exc


class BoothTests(unittest.TestCase):
    """Use a real video stream and control the timing of recognition replies."""

    @classmethod
    def setUpClass(cls):
        cls.driver = sync_playwright().start()
        cls.browser = cls.driver.chromium.launch(
            channel=os.getenv("BROWSER_CHANNEL"),
            args=[
                "--use-fake-device-for-media-stream",
                "--use-fake-ui-for-media-stream",
            ],
        )

    @classmethod
    def tearDownClass(cls):
        cls.browser.close()
        cls.driver.stop()

    def setUp(self):
        self.page = self.browser.new_page()
        self.addCleanup(self.page.close)
        self.uploads = []
        self.page.route("**/rounds/**", self.hold_upload)
        self.page.goto(os.getenv("BOOTH_URL", "http://127.0.0.1:5000/play"))
        self.action = self.page.locator("#action")
        self.status = self.page.locator("#status-title")

    def hold_upload(self, route):
        """Keep the request pending until the test supplies the response."""
        self.uploads.append(route)

    def capture(self):
        """Run the visible timer and wait for the actual JPEG request."""
        self.action.click()
        expect(self.action).to_have_text("Start countdown")
        with self.page.expect_request("**/rounds/**"):
            self.action.click()
            for seconds in ("3", "2", "1"):
                expect(self.page.locator("#count")).to_have_text(seconds)
        expect(self.status).to_have_text("Checking your expression…")
        expect(self.page.locator("#photo")).to_be_visible()
        self.assertIsNone(self.page.locator("video").evaluate("(v) => v.srcObject"))
        route = self.uploads[-1]
        self.assertEqual(route.request.headers["content-type"], "image/jpeg")
        self.assertTrue(route.request.post_data_buffer.startswith(b"\xff\xd8\xff"))
        return route

    def test_match_and_new_round(self):
        """A match reveals the detected expression and deals a new card."""
        route = self.capture()
        target = route.request.url.rsplit("/", 1)[-1]
        route.fulfill(json={"target": target, "detected": target, "success": True})
        expect(self.status).to_have_text("It's a match!")
        expect(self.page.locator("#status-detail")).to_contain_text(target)
        self.page.get_by_role("link", name="New round").click()
        expect(self.action).to_have_text("Enable camera")
        expect(self.page.locator("#expression")).not_to_have_text(target.capitalize())
        next_url = self.page.locator("#booth").get_attribute("data-check-url")
        self.assertNotEqual(urlsplit(route.request.url).path, next_url)

    def test_service_retry_and_miss(self):
        """A retry sends the original photo and can return a non-match."""
        first = self.capture()
        first.fulfill(status=503, json={"error": "recognition_unavailable"})
        expect(self.status).to_have_text("Photo captured")
        expect(self.page.locator("#status-detail")).to_contain_text(
            "Expression recognition is unavailable"
        )
        expect(self.page.locator("#photo")).to_be_visible()
        expect(self.action).to_have_text("Retry check")
        with self.page.expect_request("**/rounds/**"):
            self.action.click()
        retry = self.uploads[-1]
        self.assertEqual(first.request.url, retry.request.url)
        self.assertEqual(first.request.post_data_buffer, retry.request.post_data_buffer)
        target = retry.request.url.rsplit("/", 1)[-1]
        detected = "neutral" if target != "neutral" else "happy"
        retry.fulfill(json={"target": target, "detected": detected, "success": False})
        expect(self.status).to_have_text("Not quite this time.")
        expect(self.page.locator("#status-detail")).to_contain_text(
            f"Detected: {detected}"
        )

    def test_no_face_then_retake(self):
        """No-face responses let the player retake the same prompt."""
        prompt = self.page.locator("#expression").inner_text()
        self.capture().fulfill(status=422, json={"error": "no_face"})
        expect(self.status).to_have_text("No face found")
        self.action.click()
        expect(self.action).to_have_text("Start countdown")
        expect(self.page.locator("#photo")).to_be_hidden()
        expect(self.page.locator("#expression")).to_have_text(prompt)

    def test_denied_camera(self):
        """Permission errors offer an actionable recovery."""
        self.page.evaluate("""() => {
            navigator.mediaDevices.getUserMedia = () =>
                Promise.reject(new DOMException('Denied', 'NotAllowedError'));
        }""")
        self.action.click()
        expect(self.status).to_have_text("Camera unavailable")
        expect(self.action).to_have_text("Try camera again")
        self.assertFalse(self.uploads)

    def test_cancel_timer(self):
        """Turning off the camera during countdown must prevent capture."""
        self.action.click()
        expect(self.action).to_have_text("Start countdown")
        self.action.click()
        self.page.get_by_role("button", name="Cancel").click()
        self.page.wait_for_timeout(3100)
        expect(self.action).to_have_text("Enable camera")
        expect(self.page.locator("#photo")).to_be_hidden()
        self.assertFalse(self.uploads)

    def test_mobile_layout(self):
        """At phone width the target sits above the camera without sideways scrolling."""
        self.page.set_viewport_size({"width": 375, "height": 812})
        fits = self.page.evaluate("document.documentElement.scrollWidth <= innerWidth")
        self.assertTrue(fits)
        card = self.page.locator(".prompt-card").bounding_box()
        camera = self.page.locator(".camera-panel").bounding_box()
        self.assertLess(card["y"], camera["y"])


if __name__ == "__main__":
    unittest.main()
