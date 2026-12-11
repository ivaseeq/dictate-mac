"""Identify the frontmost window and focused control without reading their contents."""

from dataclasses import dataclass

import objc
from AppKit import NSWorkspace
from CoreFoundation import CFEqual, CFRange
from Foundation import NSBundle
from Quartz import CGPreflightPostEventAccess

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
