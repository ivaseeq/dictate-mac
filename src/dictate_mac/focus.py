"""Identify the frontmost window and focused control without reading their contents."""

import logging
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import objc
from AppKit import (
    NSRunningApplication,
    NSWorkspace,
    NSWorkspaceApplicationKey,
    NSWorkspaceDidActivateApplicationNotification,
    NSWorkspaceDidLaunchApplicationNotification,
)
from CoreFoundation import CFEqual, CFRange
from Foundation import NSBundle, NSOperationQueue
from Quartz import CGPreflightPostEventAccess

logger = logging.getLogger(__name__)
_CODEX_BUNDLE_ID = "com.openai.codex"
_ENHANCED_UI = "AXEnhancedUserInterface"

# The bundle already includes PyObjC and CoreFoundation. Bind only the AX calls
# we need, with ownership metadata for copied values on the worker thread.
_services = NSBundle.bundleWithPath_("/System/Library/Frameworks/ApplicationServices.framework")
_ax = b"^{__AXUIElement=}"
objc.loadBundleFunctions(_services, globals(), [
    ("AXUIElementGetTypeID", b"Q"),
    ("AXValueGetTypeID", b"Q"),
])
objc.registerCFSignature("AXUIElementRef", _ax, AXUIElementGetTypeID())
_ax_value = b"^{__AXValue=}"
objc.registerCFSignature("AXValueRef", _ax_value, AXValueGetTypeID())
objc.loadBundleFunctions(_services, globals(), [
    ("AXValueGetValue", b"B" + _ax_value + b"Io^" + CFRange.__typestr__),
    ("AXUIElementCreateApplication", _ax + b"i", "", {"retval": {"already_cfretained": True}}),
    ("AXUIElementSetMessagingTimeout", b"i" + _ax + b"f"),
    ("AXUIElementSetAttributeValue", b"i" + _ax + b"@@"),
    ("AXUIElementCopyAttributeValue", b"i" + _ax + b"@o^@", "",
     {"arguments": {2: {"already_cfretained": True}}}),
])


def _attribute(element, key):
    error, value = AXUIElementCopyAttributeValue(element, key, None)
    return value if error == 0 else None


def _focused_control():
    application = NSWorkspace.sharedWorkspace().frontmostApplication()
    if application is None:
        return None
    pid = application.processIdentifier()
    app = AXUIElementCreateApplication(pid)
    AXUIElementSetMessagingTimeout(app, 0.2)
    window = _attribute(app, "AXFocusedWindow")
    field = _attribute(app, "AXFocusedUIElement")
    if window is None or field is None:
        return None
    return FocusTarget(pid, window, field)


@dataclass(frozen=True, eq=False)
class FocusTarget:
    pid: int
    window: object
    field: object

    @classmethod
    def capture(cls):
        if not CGPreflightPostEventAccess():
            return None
        target = _focused_control()
        if target is None:
            return None
        AXUIElementSetMessagingTimeout(target.field, 0.2)
        # A window or a generic container cannot distinguish two input fields.
        if _attribute(target.field, "AXRole") not in ("AXTextArea", "AXTextField", "AXComboBox"):
            return None
        if _attribute(target.field, "AXSubrole") == "AXSecureTextField":
            return None
        return target

    def is_current(self):
        current = _focused_control()
        return bool(current and self.pid == current.pid
                    and CFEqual(self.window, current.window) and CFEqual(self.field, current.field))


    def can_insert(self):
        if not self.is_current():
            return False
        error, selected = AXUIElementCopyAttributeValue(self.field, "AXSelectedTextRange", None)
        if error != 0 or selected is None:
            return False
        ok, span = AXValueGetValue(selected, 4, None)  # kAXValueCFRangeType
        return bool(ok and span.length == 0)


def _prepare_codex_accessibility(application):
    with objc.autorelease_pool():
        if (
            not CGPreflightPostEventAccess()
            or application.isTerminated()
            or application.bundleIdentifier() != _CODEX_BUNDLE_ID
        ):
            return
        app = AXUIElementCreateApplication(application.processIdentifier())
        AXUIElementSetMessagingTimeout(app, 0.2)
        if _attribute(app, _ENHANCED_UI) is not False or application.isTerminated():
            return

        # Codex mirrors Chromium's assistive-technology switch. Enabling it
        # is asynchronous and can take longer than the initial focus capture.
        # https://www.chromium.org/developers/design-documents/accessibility/
        AXUIElementSetAttributeValue(app, _ENHANCED_UI, True)
        # The setter can report an AX error even when the value has changed.
        if _attribute(app, _ENHANCED_UI) is True:
            logger.debug("Enabled the Codex accessibility tree")


class CodexAccessibility:
    """Prepare Codex's accessibility tree independently of dictation."""

    def __init__(self):
        self._center = NSWorkspace.sharedWorkspace().notificationCenter()
        self._observations = []
        self._worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="codex-accessibility")
        self._pending = {}
        self._stopped = False

    def start(self):
        for event in (
            NSWorkspaceDidLaunchApplicationNotification,
            NSWorkspaceDidActivateApplicationNotification,
        ):
            self._observations.append(self._center.addObserverForName_object_queue_usingBlock_(
                event, None, NSOperationQueue.mainQueue(), self._application_changed,
            ))
        for application in NSRunningApplication.runningApplicationsWithBundleIdentifier_(_CODEX_BUNDLE_ID):
            self._schedule(application)

    def stop(self):
        self._stopped = True
        for observation in self._observations:
            self._center.removeObserver_(observation)
        self._observations.clear()
        self._worker.shutdown(wait=False, cancel_futures=True)

    def _application_changed(self, notification):
        self._schedule((notification.userInfo() or {}).get(NSWorkspaceApplicationKey))

    def _schedule(self, application):
        if self._stopped or application is None or application.bundleIdentifier() != _CODEX_BUNDLE_ID:
            return
        self._pending = {pid: job for pid, job in self._pending.items() if not job.done()}
        pid = application.processIdentifier()
        job = self._pending.get(pid)
        # Keep one trailing request when activation arrives during a launch
        # check. The app may export the attribute only after that first check.
        if job is None or job.running():
            self._pending[pid] = self._worker.submit(_prepare_codex_accessibility, application)
