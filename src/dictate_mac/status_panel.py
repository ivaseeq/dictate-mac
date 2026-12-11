"""Click-through dictation feedback for the menu bar app."""

import AppKit as AK
from PyObjCTools import AppHelper

from dictate_mac.state import State


class StatusPanel:
    def __init__(self) -> None:
        self._panel = None
        self._revision = 0
        self._scheduled = 0

    def notify(self, state: State, status: str | None) -> None:
        """Marshal worker transitions to the main AppKit run loop."""
        self._scheduled += 1
        AppHelper.callAfter(self._deliver, self._scheduled, state, status)

    def _deliver(self, token, state, status):
        if token == self._scheduled:
            self._update(state, status)

    def _build(self) -> None:
        panel = AK.NSPanel.alloc().initWithContentRect_styleMask_backing_defer_(
            ((0, 0), (226, 52)), AK.NSWindowStyleMaskNonactivatingPanel,
            AK.NSBackingStoreBuffered, False,
        )
        panel.setLevel_(AK.NSStatusWindowLevel)
        panel.setCollectionBehavior_(
            AK.NSWindowCollectionBehaviorCanJoinAllSpaces
            | AK.NSWindowCollectionBehaviorFullScreenAuxiliary
        )
        panel.setHidesOnDeactivate_(False)
        panel.setIgnoresMouseEvents_(True)
        panel.setOpaque_(False)
        panel.setBackgroundColor_(AK.NSColor.clearColor())
        view = panel.contentView()
        view.setWantsLayer_(True)
        view.layer().setCornerRadius_(14)
        view.layer().setBackgroundColor_(AK.NSColor.colorWithWhite_alpha_(0.12, 0.96).CGColor())

        for title, size, y, white in (("DictateMac", 11, 28, 0.78), ("", 15, 7, 1.0)):
            label = AK.NSTextField.labelWithString_(title)
            label.setFrame_(((14, y), (198, 20)))
            label.setFont_(AK.NSFont.systemFontOfSize_weight_(size, AK.NSFontWeightMedium))
            label.setTextColor_(AK.NSColor.colorWithWhite_alpha_(white, 1))
            view.addSubview_(label)
            if title:
                self._heading = label
        self._label = label
        self._panel = panel

    def _update(self, state: State, status: str | None) -> None:
        self._revision += 1
        label = status or {
            State.RECORDING: "Recording…",
            State.TRANSCRIBING: "Transcribing…",
            State.TYPING: "Inserting text…",
            State.ERROR: "Error — see app logs",
            State.LOADING_MODEL: "Loading model…",
            State.DOWNLOADING_MODEL: "Downloading model…",
        }.get(state)
        if label is None:
            if self._panel is not None:
                self._panel.orderOut_(None)
            return
        screen = AK.NSScreen.mainScreen()
        if screen is None:
            return
        if self._panel is None:
            self._build()
        panel = self._panel
        width, height = 270, 52
        width = min(width, screen.visibleFrame().size.width)
        panel.setContentSize_((width, height))
        self._heading.setFrame_(((14, height - 24), (width - 28, 20)))
        self._label.setFrame_(((14, 7), (width - 28, height - 32)))
        self._label.setLineBreakMode_(AK.NSLineBreakByTruncatingTail)
        self._label.setStringValue_(label)
        frame = screen.visibleFrame()
        panel.setFrameOrigin_((
            round(frame.origin.x + (frame.size.width - panel.frame().size.width) / 2),
            frame.origin.y + 28,
        ))
        panel.orderFrontRegardless()
        if state in (State.READY, State.ERROR):
            AppHelper.callLater(2.2, self._dismiss, self._revision)

    def _dismiss(self, revision: int) -> None:
        if revision == self._revision:
            self._panel.orderOut_(None)
