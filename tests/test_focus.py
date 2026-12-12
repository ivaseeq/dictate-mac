"""Codex accessibility preparation and the existing focus safety boundary."""

import unittest
from concurrent.futures import Future
from unittest.mock import Mock, call, patch

from dictate_mac import focus


def application(bundle_id="com.openai.codex", pid=123):
    app = Mock()
    app.bundleIdentifier.return_value = bundle_id
    app.processIdentifier.return_value = pid
    app.isTerminated.return_value = False
    return app


class CodexAccessibilityTests(unittest.TestCase):
    def setUp(self):
        def install_mock(name):
            patcher = patch.object(focus, name)
            self.addCleanup(patcher.stop)
            return patcher.start()

        self.trusted = install_mock("CGPreflightPostEventAccess")
        self.trusted.return_value = True
        self.create_ax_app = install_mock("AXUIElementCreateApplication")
        self.timeout = install_mock("AXUIElementSetMessagingTimeout")
        self.get = install_mock("_attribute")
        self.enable = install_mock("AXUIElementSetAttributeValue")
        self.app = application()
        self.ax_app = self.create_ax_app.return_value

    def test_false_flag_is_enabled_even_when_setter_reports_error(self):
        self.get.side_effect = [False, True]
        self.enable.return_value = -25208
        with self.assertLogs(focus.__name__, level="DEBUG"):
            focus._prepare_codex_accessibility(self.app)
        self.create_ax_app.assert_called_once_with(123)
        self.timeout.assert_called_once_with(self.ax_app, 0.2)
        self.enable.assert_called_once_with(self.ax_app, "AXEnhancedUserInterface", True)
        self.assertEqual(self.get.call_args_list, [call(self.ax_app, "AXEnhancedUserInterface")] * 2)

    def test_already_enabled_and_unsupported_flags_are_left_alone(self):
        for value in (True, None):
            with self.subTest(value=value):
                self.get.return_value = value
                focus._prepare_codex_accessibility(self.app)
        self.enable.assert_not_called()

    def test_wrong_application_and_denied_permission_do_not_open_ax(self):
        focus._prepare_codex_accessibility(application("com.apple.TextEdit"))
        self.trusted.return_value = False
        focus._prepare_codex_accessibility(self.app)
        self.create_ax_app.assert_not_called()

    def test_process_exit_between_query_and_write_does_not_write(self):
        self.app.isTerminated.side_effect = [False, True]
        self.get.return_value = False
        focus._prepare_codex_accessibility(self.app)
        self.enable.assert_not_called()

    def test_activation_queues_one_more_check_and_accepts_a_new_pid(self):
        current = self.app
        replacement = application(pid=234)
        with patch.object(focus, "NSWorkspace") as workspace, patch.object(
            focus, "NSRunningApplication"
        ) as running, patch.object(focus, "ThreadPoolExecutor") as executor:
            center = workspace.sharedWorkspace.return_value.notificationCenter.return_value
            center.addObserverForName_object_queue_usingBlock_.side_effect = ["launch", "activate"]
            running.runningApplicationsWithBundleIdentifier_.return_value = [current]
            first, trailing, second = Future(), Future(), Future()
            first.set_running_or_notify_cancel()
            worker = executor.return_value
            worker.submit.side_effect = [first, trailing, second]

            watcher = focus.CodexAccessibility()
            watcher.start()
            notifications = center.addObserverForName_object_queue_usingBlock_.call_args_list
            self.assertEqual([item.args[0] for item in notifications], [
                focus.NSWorkspaceDidLaunchApplicationNotification,
                focus.NSWorkspaceDidActivateApplicationNotification,
            ])
            same_pid = Mock()
            same_pid.userInfo.return_value = {focus.NSWorkspaceApplicationKey: current}
            notifications[1].args[3](same_pid)
            notifications[1].args[3](same_pid)
            self.assertEqual(worker.submit.call_count, 2)

            new_pid = Mock()
            new_pid.userInfo.return_value = {focus.NSWorkspaceApplicationKey: replacement}
            notifications[0].args[3](new_pid)
            self.assertEqual(worker.submit.call_args_list, [
                call(focus._prepare_codex_accessibility, current),
                call(focus._prepare_codex_accessibility, current),
                call(focus._prepare_codex_accessibility, replacement),
            ])
            watcher.stop()
            notifications[1].args[3](same_pid)
            self.assertEqual(worker.submit.call_count, 3)
            self.assertEqual(center.removeObserver_.call_args_list, [call("launch"), call("activate")])
            worker.shutdown.assert_called_once_with(wait=False, cancel_futures=True)


class FocusSafetyTests(unittest.TestCase):
    def test_accessibility_group_is_not_a_valid_capture(self):
        target = focus.FocusTarget(123, "window", "group")
        with patch.object(focus, "CGPreflightPostEventAccess", return_value=True), patch.object(
            focus, "_focused_control", return_value=target,
        ), patch.object(focus, "AXUIElementSetMessagingTimeout"), patch.object(
            focus, "_attribute", return_value="AXGroup",
        ):
            self.assertIsNone(focus.FocusTarget.capture())

    def test_original_target_rejects_another_field_in_the_same_window(self):
        target = focus.FocusTarget(123, "same-window", "first-field")
        other = focus.FocusTarget(123, "same-window", "second-field")
        with patch.object(focus, "_focused_control", return_value=other), patch.object(
            focus, "AXUIElementCopyAttributeValue",
        ) as selection:
            self.assertFalse(target.can_insert())
            selection.assert_not_called()

    def test_current_field_with_selected_text_still_rejects_insertion(self):
        target = focus.FocusTarget(123, "window", "field")
        with patch.object(focus, "_focused_control", return_value=target), patch.object(
            focus, "AXUIElementCopyAttributeValue", return_value=(0, object()),
        ), patch.object(focus, "AXValueGetValue", return_value=(True, focus.CFRange(0, 1))):
            self.assertFalse(target.can_insert())


if __name__ == "__main__":
    unittest.main()
