from __future__ import annotations

import re
from datetime import datetime
from pathlib import Path

from PySide6.QtCore import QSize, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QIcon, QKeySequence, QPainter, QTextCursor, QTextOption
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QGraphicsDropShadowEffect,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QSizeGrip,
    QStyle,
    QStyledItemDelegate,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from live_caption.hotkey import GlobalHotkeys, copy_and_paste, to_pynput
from live_caption.recognition import RecognitionService
from live_caption.storage import LocalStore
from live_caption.streaming_recognition import (
    STREAMING_MODEL_ID,
    STREAMING_MODEL_LABEL,
    locate_nemo_cli,
    locate_nemotron_model,
    NemotronStreamingService,
)


MODEL_MINIMUM_BYTES = {
    "base.en": 100_000_000,
    "small.en": 300_000_000,
    "medium.en": 1_000_000_000,
}
PANDA_ICON_PATH = Path(__file__).resolve().parent.parent / "assets" / "panda.png"


def _model_is_installed(models_dir: Path, name: str) -> bool:
    model_dir = models_dir / f"faster-whisper-{name}"
    model_file = model_dir / "model.bin"
    try:
        return model_file.is_file() and model_file.stat().st_size >= MODEL_MINIMUM_BYTES[name]
    except OSError:
        return False


class ShortcutEdit(QLineEdit):
    def __init__(self, value: str):
        super().__init__(value)
        self.setReadOnly(True)
        self.setPlaceholderText("Click here, then press a shortcut")

    def keyPressEvent(self, event) -> None:
        if event.key() in (Qt.Key.Key_Control, Qt.Key.Key_Alt, Qt.Key.Key_Shift, Qt.Key.Key_Meta):
            return
        if event.key() == Qt.Key.Key_Escape:
            self.clearFocus()
            return
        modifiers = event.modifiers() & (
            Qt.KeyboardModifier.ControlModifier
            | Qt.KeyboardModifier.AltModifier
            | Qt.KeyboardModifier.ShiftModifier
            | Qt.KeyboardModifier.MetaModifier
        )
        sequence = QKeySequence(int(event.key()) | int(modifiers))
        value = sequence.toString(QKeySequence.SequenceFormat.PortableText)
        if value:
            self.setText(value.replace("Meta+", "Win+"))
        event.accept()


class DraggableHeader(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self._drag_offset = None

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._drag_offset = event.globalPosition().toPoint() - self.window().frameGeometry().topLeft()
            event.accept()

    def mouseMoveEvent(self, event) -> None:
        if self._drag_offset is not None and event.buttons() & Qt.MouseButton.LeftButton:
            self.window().move(event.globalPosition().toPoint() - self._drag_offset)
            event.accept()

    def mouseReleaseEvent(self, event) -> None:
        self._drag_offset = None
        event.accept()


class OptionDelegate(QStyledItemDelegate):
    """Draw settings choices as roomy title-and-description rows."""

    def sizeHint(self, option, index):
        return QSize(max(option.rect.width(), 320), 54)

    def paint(self, painter: QPainter, option, index) -> None:
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        row = option.rect.adjusted(3, 2, -3, -2)
        selected = bool(option.state & QStyle.StateFlag.State_Selected)
        hovered = bool(option.state & QStyle.StateFlag.State_MouseOver)
        background = QColor("#E8F3FF" if selected else "#F4F8FC" if hovered else "#FFFFFF")
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(background)
        painter.drawRoundedRect(row, 9, 9)

        title_font = QFont(option.font)
        title_font.setPointSize(10)
        title_font.setWeight(QFont.Weight.DemiBold)
        painter.setFont(title_font)
        painter.setPen(QColor("#242A33"))
        painter.drawText(row.adjusted(13, 5, -10, -26), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, index.data())

        description = index.data(Qt.ItemDataRole.UserRole + 1) or ""
        detail_font = QFont(option.font)
        detail_font.setPointSize(8)
        painter.setFont(detail_font)
        painter.setPen(QColor("#6A7482"))
        painter.drawText(row.adjusted(13, 25, -10, -4), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, description)
        painter.restore()


def _style_option_combo(combo: QComboBox) -> None:
    combo.setItemDelegate(OptionDelegate(combo))
    combo.setMinimumHeight(44)
    combo.view().setMinimumWidth(360)
    combo.view().setMouseTracking(True)


class SettingsDialog(QDialog):
    def __init__(
        self,
        source: str,
        hotkey: str,
        listen_hotkey: str,
        model: str,
        available_models: list[str],
        parent=None,
    ):
        super().__init__(parent)
        self.setWindowFlags(
            Qt.WindowType.Dialog
            | Qt.WindowType.WindowTitleHint
            | Qt.WindowType.WindowSystemMenuHint
            | Qt.WindowType.WindowCloseButtonHint
            | Qt.WindowType.WindowStaysOnTopHint
        )
        self.setWindowTitle("Caption settings")
        self.setWindowIcon(parent.windowIcon() if parent is not None else QIcon(str(PANDA_ICON_PATH)))
        self.setModal(True)
        self.setFont(QFont("Segoe UI", 10))
        self.setMinimumSize(500, 420)
        self.resize(530, 456)

        self.source = QComboBox()
        self.source.setMaxVisibleItems(3)
        _style_option_combo(self.source)
        self.source.addItem("System audio", "system")
        self.source.setItemData(0, "Sound playing from your computer", Qt.ItemDataRole.UserRole + 1)
        self.source.addItem("Microphone", "microphone")
        self.source.setItemData(1, "Your selected microphone input", Qt.ItemDataRole.UserRole + 1)
        self.source.addItem("System + microphone", "both")
        self.source.setItemData(2, "Listen to both sources at the same time", Qt.ItemDataRole.UserRole + 1)
        self.source.setCurrentIndex(max(0, self.source.findData(source)))

        self.hotkey = ShortcutEdit(hotkey)
        self.listen_hotkey = ShortcutEdit(listen_hotkey)
        self.model = QComboBox()
        self.model.setMaxVisibleItems(max(2, len(available_models)))
        self.model.setMinimumContentsLength(34)
        self.model.setMinimumWidth(340)
        self.model.setObjectName("modelSelector")
        _style_option_combo(self.model)
        self.model.setToolTip("base.en provides fast live text; the larger available model revises sentences after pauses.")
        for name in available_models or ["small.en"]:
            if name == STREAMING_MODEL_ID:
                label = STREAMING_MODEL_LABEL
            elif name == "base.en":
                refiner = "medium.en" if "medium.en" in available_models else (
                    "small.en" if "small.en" in available_models else None
                )
                label = f"Fast live · base.en → {refiner} refine" if refiner else "Fast live · base.en"
            elif name == "medium.en":
                label = "Higher accuracy · medium.en (slower)"
            else:
                label = "small.en · balanced accuracy"
            index = self.model.count()
            self.model.addItem(label, name)
            description = {
                STREAMING_MODEL_ID: "Continuous low-latency recognition with Nemotron",
                "base.en": "Fast captions with optional sentence refinement",
                "medium.en": "Higher accuracy, with more processing time",
                "small.en": "A balance of speed and accuracy",
            }.get(name, "Local English speech recognition")
            self.model.setItemData(index, description, Qt.ItemDataRole.UserRole + 1)
        self.model.setCurrentIndex(max(0, self.model.findData(model)))
        form = QFormLayout()
        form.setVerticalSpacing(14)
        form.addRow("Listen to", self.source)
        form.addRow("Start / stop", self.listen_hotkey)
        form.addRow("Paste transcript", self.hotkey)
        form.addRow("Speech model", self.model)

        intro = QLabel("Choose your audio, shortcuts, and speech model.")
        intro.setWordWrap(True)
        self.model_hint = QLabel()
        self.model_hint.setWordWrap(True)
        if STREAMING_MODEL_ID in available_models:
            self.model_hint.setText("Installed: Nemotron 3.5 streaming. Runs locally on CPU and accepts audio as it arrives.")
        elif {"base.en", "medium.en"}.issubset(set(available_models)):
            self.model_hint.setText("Installed: base.en + medium.en. Fast live captions are revised with medium.en after each pause.")
        elif {"base.en", "small.en"}.issubset(set(available_models)):
            self.model_hint.setText("Installed: base.en + small.en. Fast live captions are revised with small.en after each pause.")
        elif "base.en" not in available_models:
            self.model_hint.setText("For lower latency, download the fast model once with: python download_model.py --model base.en")
        elif "medium.en" not in available_models:
            self.model_hint.setText("For stronger sentence correction, download medium.en once with: python download_model.py --model medium.en")
        else:
            self.model_hint.setText("Add small.en for balanced sentence correction: python download_model.py --model small.en")
        if STREAMING_MODEL_ID not in available_models:
            self.model_hint.setText(
                f"{self.model_hint.text()} To enable true streaming, install NeMo-Speech and its Nemotron model once; see README."
            )
        self.model_hint.setObjectName("modelHint")
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Cancel | QDialogButtonBox.StandardButton.Save
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(22, 18, 22, 18)
        layout.setSpacing(14)
        brand = QHBoxLayout()
        brand.setSpacing(12)
        brand_icon = QLabel()
        brand_icon.setPixmap(QIcon(str(PANDA_ICON_PATH)).pixmap(QSize(44, 44)))
        brand_icon.setFixedSize(44, 44)
        brand.addWidget(brand_icon)
        brand_copy = QVBoxLayout()
        brand_copy.setSpacing(2)
        brand_title = QLabel("Panda captions")
        brand_title.setObjectName("brandTitle")
        brand_subtitle = QLabel("Your friendly, private live caption companion")
        brand_subtitle.setObjectName("brandSubtitle")
        brand_copy.addWidget(brand_title)
        brand_copy.addWidget(brand_subtitle)
        brand.addLayout(brand_copy, 1)
        layout.addLayout(brand)
        layout.addWidget(intro)
        layout.addLayout(form)
        if self.model_hint.text():
            layout.addWidget(self.model_hint)
        layout.addWidget(buttons)
        self.setStyleSheet(
            """
            QDialog { background: #F3F6FA; color: #242528; }
            QLabel { color: #303136; }
            QLabel#brandTitle { color: #202833; font-size: 16px; font-weight: 700; }
            QLabel#brandSubtitle { color: #788391; font-size: 9pt; }
            QFormLayout QLabel { color: #555960; font-size: 10pt; font-weight: 600; }
            QLabel#modelHint { color: #656a72; font-size: 9pt; padding-top: 2px; }
            QComboBox, QLineEdit {
                background: #FFFFFF; color: #242528; border: 1px solid #D8E0E9;
                border-radius: 11px; padding: 8px 12px; min-height: 26px;
            }
            QComboBox:hover, QLineEdit:hover { border-color: #8BBCEB; }
            QComboBox:focus, QLineEdit:focus { border: 1px solid #4B9BE5; background: #FFFFFF; }
            QComboBox::drop-down { border: none; width: 30px; }
            QComboBox QAbstractItemView {
                background: #FFFFFF; color: #242528; border: 1px solid #D8E0E9;
                selection-background-color: transparent; selection-color: #202124;
                padding: 6px; outline: 0; border-radius: 12px;
            }
            QComboBox QAbstractItemView::item { min-height: 52px; padding: 2px; }
            QPushButton {
                background: #FFFFFF; color: #303946; border: 1px solid #D8E0E9;
                border-radius: 10px; padding: 9px 18px; font-weight: 600;
            }
            QPushButton:hover { background: #EAF4FF; border-color: #8BBCEB; }
            """
        )


class MainWindow(QMainWindow):
    caption_ready = Signal(str, str)
    status_ready = Signal(str)
    error_ready = Signal(str)
    paste_requested = Signal()
    toggle_listening_requested = Signal()

    def __init__(self, app_root: Path):
        super().__init__()
        self.setFont(QFont("Segoe UI", 10))
        self.setWindowTitle("Live captions")
        self.setWindowIcon(QIcon(str(PANDA_ICON_PATH)))
        self.setWindowFlags(
            Qt.WindowType.Window
            | Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        screen = QApplication.primaryScreen()
        available_width = screen.availableGeometry().width() if screen is not None else 1280
        self.resize(min(1200, max(580, available_width - 40)), 152)
        self.setMinimumSize(580, 124)

        self.store = LocalStore()
        self.entries = self.store.load_transcript()
        self._transcript_dirty = False
        self._save_timer = QTimer(self)
        self._save_timer.setInterval(2000)
        self._save_timer.timeout.connect(self._save_live_transcript)
        self._save_timer.start()
        saved = self.store.load_settings()
        self.models_dir = app_root / "models"
        self.available_models = [
            name for name in ("base.en", "small.en", "medium.en")
            if _model_is_installed(self.models_dir, name)
        ]
        self.nemo_cli = locate_nemo_cli()
        self.nemotron_model_path = locate_nemotron_model() if self.nemo_cli else None
        if self.nemo_cli and self.nemotron_model_path is not None:
            self.available_models.insert(0, STREAMING_MODEL_ID)
        saved_model = saved.get("model")
        self._model_user_selected = bool(saved.get("model_user_selected", False))
        if self._model_user_selected and saved_model == "small.en" and "medium.en" in self.available_models:
            # Adopt the requested fast-live + stronger-final-pass setup when the
            # newly installed medium.en model becomes available.
            self.model_name = "base.en" if "base.en" in self.available_models else "small.en"
            self._model_user_selected = False
        else:
            self.model_name = saved_model if self._model_user_selected and saved_model in self.available_models else (
                STREAMING_MODEL_ID if STREAMING_MODEL_ID in self.available_models else (
                    "base.en" if "base.en" in self.available_models else "small.en"
                )
            )
        self._listening = False
        self._error_shown = False
        self._closing = False
        self._settings_dialog: SettingsDialog | None = None
        self._resume_after_model_load = False
        self.session_text = ""
        self.display_text = ""
        self.session_source = ""

        self.source = QComboBox()
        self.source.setMaxVisibleItems(3)
        self.source.addItem("System audio", "system")
        self.source.addItem("Microphone", "microphone")
        self.source.addItem("System + microphone", "both")
        index = self.source.findData(saved.get("source", "system"))
        self.source.setCurrentIndex(max(index, 0))
        self.hotkey = ShortcutEdit(saved.get("hotkey", "Ctrl+Alt+V"))
        self.listen_hotkey = ShortcutEdit(saved.get("listen_hotkey", "Ctrl+Alt+S"))

        self.start_button = QPushButton("Start listening")
        self.start_button.setObjectName("listenButton")
        self.start_button.setToolTip(f"Start or stop live captioning ({self.listen_hotkey.text()})")
        self.start_button.setEnabled(False)
        self.start_button.clicked.connect(self._toggle_listening)

        self.settings_button = QPushButton("⚙")
        self.settings_button.setObjectName("chromeButton")
        self.settings_button.setToolTip("Caption settings")
        self.settings_button.clicked.connect(self._open_settings)

        self.minimize_button = QPushButton("—")
        self.minimize_button.setObjectName("chromeButton")
        self.minimize_button.setToolTip("Minimize captions")
        self.minimize_button.clicked.connect(self.showMinimized)

        self.close_button = QPushButton("×")
        self.close_button.setObjectName("closeButton")
        self.close_button.setToolTip("Close Live Caption")
        self.close_button.clicked.connect(self.close)

        self.status_label = QLabel("Loading model…")
        self.status_label.setObjectName("statusLabel")
        self.status_label.setToolTip("The local English speech model is loading.")

        self.title_label = QLabel("Live captions")
        self.title_label.setObjectName("titleLabel")
        self.panda_mark = QLabel()
        self.panda_mark.setPixmap(QIcon(str(PANDA_ICON_PATH)).pixmap(QSize(32, 32)))
        self.panda_mark.setFixedSize(32, 32)
        for label in (self.status_label, self.title_label, self.panda_mark):
            label.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)

        self.caption_box = QPlainTextEdit()
        self.caption_box.setObjectName("captionBox")
        self.caption_box.setReadOnly(True)
        self.caption_box.setMaximumBlockCount(8)
        self.caption_box.setLineWrapMode(QPlainTextEdit.LineWrapMode.WidgetWidth)
        self.caption_box.setCenterOnScroll(False)
        text_option = self.caption_box.document().defaultTextOption()
        text_option.setAlignment(Qt.AlignmentFlag.AlignHCenter)
        self.caption_box.document().setDefaultTextOption(text_option)
        self._render_recent_history()

        self.ready_label = QLabel("Ready to show live captions in English (United States)")
        self.ready_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.ready_label.setWordWrap(True)
        self.ready_label.setObjectName("readyLabel")
        self.caption_stack = QStackedWidget()
        self.caption_stack.addWidget(self.ready_label)
        self.loading_page = QWidget()
        loading_layout = QVBoxLayout(self.loading_page)
        loading_layout.setContentsMargins(8, 2, 8, 2)
        loading_layout.setSpacing(3)
        loading_layout.addStretch(1)
        self.loading_logo = QLabel()
        self.loading_logo.setPixmap(QIcon(str(PANDA_ICON_PATH)).pixmap(QSize(48, 48)))
        self.loading_logo.setFixedSize(48, 48)
        self.loading_logo.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.loading_logo.setObjectName("loadingLogo")
        loading_layout.addWidget(self.loading_logo, 0, Qt.AlignmentFlag.AlignHCenter)
        self.loading_title = QLabel("Getting captions ready")
        self.loading_title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.loading_title.setObjectName("loadingTitle")
        loading_layout.addWidget(self.loading_title)
        self.loading_subtitle = QLabel("Loading your local speech model…")
        self.loading_subtitle.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.loading_subtitle.setObjectName("loadingSubtitle")
        loading_layout.addWidget(self.loading_subtitle)
        self.loading_progress = QProgressBar()
        self.loading_progress.setRange(0, 0)
        self.loading_progress.setTextVisible(False)
        self.loading_progress.setFixedSize(188, 4)
        self.loading_progress.setObjectName("loadingProgress")
        loading_layout.addWidget(self.loading_progress, 0, Qt.AlignmentFlag.AlignHCenter)
        loading_layout.addStretch(1)
        self.caption_stack.addWidget(self.loading_page)
        self.caption_stack.addWidget(self.caption_box)
        self.caption_stack.setCurrentWidget(self.loading_page)

        header = DraggableHeader()
        header.setObjectName("header")
        header_layout = QHBoxLayout(header)
        header_layout.setContentsMargins(2, 0, 2, 0)
        header_layout.setSpacing(8)
        header_layout.addWidget(self.panda_mark)
        header_layout.addWidget(self.title_label)
        header_layout.addWidget(self.status_label)
        header_layout.addStretch(1)
        header_layout.addWidget(self.settings_button)
        header_layout.addWidget(self.close_button)
        self.minimize_button.hide()

        footer = QHBoxLayout()
        footer.setContentsMargins(0, 0, 0, 0)
        footer.setSpacing(5)
        footer.addWidget(self.start_button)
        footer.addStretch(1)
        self.paste_hint = QLabel(
            f"Start / stop  {self.listen_hotkey.text()}    ·    Paste  {self.hotkey.text()}"
        )
        self.paste_hint.setObjectName("hintLabel")
        footer.addWidget(self.paste_hint)
        grip = QSizeGrip(self)
        grip.setFixedSize(8, 8)
        footer.addWidget(grip, 0, Qt.AlignmentFlag.AlignBottom)

        card = QWidget()
        card.setObjectName("captionCard")
        card_layout = QVBoxLayout(card)
        card_layout.setContentsMargins(16, 7, 16, 7)
        card_layout.setSpacing(3)
        card_layout.addWidget(header)
        card_layout.addWidget(self.caption_stack, 1)
        card_layout.addLayout(footer)

        shadow = QGraphicsDropShadowEffect(card)
        shadow.setBlurRadius(16)
        shadow.setOffset(0, 3)
        shadow.setColor(QColor(0, 0, 0, 72))
        card.setGraphicsEffect(shadow)

        root = QWidget()
        root.setObjectName("root")
        root_layout = QVBoxLayout(root)
        root_layout.setContentsMargins(4, 4, 4, 2)
        root_layout.addWidget(card)
        self.setCentralWidget(root)
        self.setStyleSheet(
            """
            QMainWindow, QWidget#root { background: transparent; }
            QWidget#captionCard {
                background: rgba(247, 248, 250, 232); color: #202124;
                border: 1px solid rgba(255, 255, 255, 190); border-radius: 12px;
            }
            QWidget#header { background: transparent; }
            QLabel { color: #25262a; }
            QLabel#titleLabel { font-size: 13px; font-weight: 650; color: #222B36; }
            QLabel#statusLabel { color: #6A7786; font-size: 10px; padding-left: 2px; }
            QLabel#hintLabel { color: #62656b; font-size: 11px; }
            QLabel#readyLabel { color: #34363a; font-size: 14px; padding: 4px 24px; }
            QLabel#loadingTitle { color: #283343; font-size: 13px; font-weight: 600; }
            QLabel#loadingSubtitle { color: #718092; font-size: 10px; }
            QProgressBar#loadingProgress { border: 0; border-radius: 2px; background: #DDE7F1; }
            QProgressBar#loadingProgress::chunk { border-radius: 2px; background: #428FD2; }
            QPlainTextEdit#captionBox {
                background: rgba(0, 0, 0, 0); color: #202124; border: 0;
                padding: 2px 12px; font-size: 18px; selection-background-color: #b8d7fa;
            }
            QPlainTextEdit#captionBox::placeholder { color: #45474c; }
            QPushButton {
                color: #25262a; background: rgba(255, 255, 255, 130); border: 0;
                border-radius: 8px; padding: 4px 12px;
            }
            QPushButton:hover { background: rgba(255, 255, 255, 210); }
            QPushButton#listenButton { background: #0f6cbd; color: white; font-weight: 600; padding: 0 11px; min-height: 22px; max-height: 22px; }
            QPushButton#listenButton:hover { background: #115ea3; }
            QPushButton#listenButton:disabled { background: rgba(0, 0, 0, 40); color: #72757a; }
            QPushButton#chromeButton, QPushButton#closeButton {
                background: transparent; border-radius: 7px; min-width: 30px;
                max-width: 30px; min-height: 28px; max-height: 28px; padding: 0;
                font-size: 16px; color: #36383c;
            }
            QPushButton#chromeButton:hover { background: rgba(0, 0, 0, 18); }
            QPushButton#closeButton:hover { background: #c42b1c; color: white; }
            """
        )

        self.caption_ready.connect(self._add_caption)
        self.status_ready.connect(self._set_status)
        self.error_ready.connect(self._show_error)
        self.paste_requested.connect(self._paste_transcript)
        self.toggle_listening_requested.connect(self._toggle_from_hotkey)
        self.service = self._create_service()
        self.hotkey_service = GlobalHotkeys(
            lambda: self.paste_requested.emit(),
            lambda: self.toggle_listening_requested.emit(),
            lambda message: self.error_ready.emit(message),
        )
        self._register_hotkeys()
        self._position_overlay()

    def _position_overlay(self) -> None:
        screen = QApplication.primaryScreen()
        if screen is None:
            return
        area = screen.availableGeometry()
        self.move(area.center().x() - self.width() // 2, area.top() + 18)

    def _open_settings(self) -> None:
        if self._settings_dialog is not None and self._settings_dialog.isVisible():
            self._settings_dialog.raise_()
            self._settings_dialog.activateWindow()
            return
        dialog = SettingsDialog(
            self.source.currentData(),
            self.hotkey.text(),
            self.listen_hotkey.text(),
            self.model_name,
            self.available_models,
            self,
        )
        dialog.setParent(self, dialog.windowFlags())
        dialog.setWindowModality(Qt.WindowModality.ApplicationModal)
        dialog.finished.connect(lambda result, current=dialog: self._settings_finished(current, result))
        self._settings_dialog = dialog
        self.lower()
        dialog.show()
        dialog.raise_()
        dialog.activateWindow()

    def _settings_finished(self, dialog: SettingsDialog, result: int) -> None:
        self._settings_dialog = None
        self.raise_()
        self.activateWindow()
        if result == QDialog.DialogCode.Accepted:
            try:
                paste_key = to_pynput(dialog.hotkey.text())
                listen_key = to_pynput(dialog.listen_hotkey.text())
            except ValueError as exc:
                self._show_error(str(exc))
                dialog.deleteLater()
                return
            if paste_key == listen_key:
                self._show_error("Choose different shortcuts for paste and start/stop.")
                dialog.deleteLater()
                return
            old_source = self.source.currentData()
            new_source = dialog.source.currentData()
            new_hotkey = dialog.hotkey.text()
            new_listen_hotkey = dialog.listen_hotkey.text()
            new_model = dialog.model.currentData()
            was_listening = self._listening
            if was_listening and (old_source != new_source or new_model != self.model_name):
                self.service.stop_capture()
                self._listening = False
                self.start_button.setText("Start listening")
            if old_source != new_source and self._listening:
                self.service.stop_capture()
            self.source.setCurrentIndex(max(0, self.source.findData(new_source)))
            self.hotkey.setText(new_hotkey)
            self.listen_hotkey.setText(new_listen_hotkey)
            self._update_hotkey_hint()
            self._register_hotkeys()
            if new_model != self.model_name:
                self._resume_after_model_load = was_listening
                self._switch_model(new_model)
            elif old_source != new_source and was_listening:
                try:
                    self.service.start_capture(new_source)
                    self.status_label.setText("Listening")
                    self._listening = True
                    self.start_button.setText("Stop listening")
                except Exception as exc:
                    self._listening = False
                    self.start_button.setText("Start listening")
                    self._show_error(f"Could not switch audio source: {exc}")
        dialog.deleteLater()

    def _create_service(self):
        on_caption = lambda source_name, text: self.caption_ready.emit(source_name, text)
        if self.model_name == STREAMING_MODEL_ID:
            if self.nemo_cli is None or self.nemotron_model_path is None:
                raise RuntimeError(
                    "Nemotron streaming is not installed. Install NeMo-Speech and download the Nemotron 3.5 model, then restart Live Caption."
                )
            return NemotronStreamingService(
                self.nemotron_model_path,
                self.nemo_cli,
                on_caption,
                self.status_ready.emit,
                self.error_ready.emit,
                initial_transcript=self.session_text,
                initial_source=self.session_source,
            )
        return RecognitionService(
            self.models_dir / f"faster-whisper-{self.model_name}",
            on_caption,
            self.status_ready.emit,
            self.error_ready.emit,
            refinement_model_path=(
                self.models_dir / f"faster-whisper-{'medium.en' if 'medium.en' in self.available_models else 'small.en'}"
                if self.model_name == "base.en" and ({"medium.en", "small.en"} & set(self.available_models))
                else None
            ),
            initial_transcript=self.session_text,
            initial_source=self.session_source,
        )

    def _switch_model(self, new_model: str) -> None:
        # Preserve the complete transcript when rebuilding the recognizer.
        self.session_text = self.service.transcript_text()
        self.service.close()
        self.model_name = new_model
        self._model_user_selected = True
        self._save_settings()
        self.start_button.setEnabled(False)
        self.start_button.setText("Start listening")
        self.status_label.setText(f"Loading {new_model}…")
        self.status_label.setToolTip("Loading the selected local speech model.")
        self.loading_subtitle.setText(f"Loading {new_model} locally…")
        self.loading_progress.show()
        if not self.display_text and not self.entries:
            self.caption_stack.setCurrentWidget(self.loading_page)
        self.service = self._create_service()

    def _save_settings(self) -> None:
        self.store.save_settings(
            {
                "source": self.source.currentData(),
                "hotkey": self.hotkey.text(),
                "listen_hotkey": self.listen_hotkey.text(),
                "model": self.model_name,
                "model_user_selected": self._model_user_selected,
            }
        )

    def _update_hotkey_hint(self) -> None:
        self.paste_hint.setText(
            f"Start / stop  {self.listen_hotkey.text()}    ·    Paste  {self.hotkey.text()}"
        )

    def _register_hotkeys(self) -> None:
        try:
            self.hotkey_service.set(self.hotkey.text(), self.listen_hotkey.text())
            self.start_button.setToolTip(f"Start or stop live captioning ({self.listen_hotkey.text()})")
            self._save_settings()
        except (ImportError, ValueError) as exc:
            self._show_error(str(exc))

    def _toggle_from_hotkey(self) -> None:
        if self._settings_dialog is not None and self._settings_dialog.isVisible():
            return
        self._toggle_listening()

    def _toggle_listening(self) -> None:
        if self._listening:
            self.service.stop_capture()
            self._listening = False
            self.start_button.setText("Start listening")
            self.status_label.setText("Ready")
            self.status_label.setToolTip("Listening stopped. Your transcript is saved on this computer.")
            self.ready_label.setText("Ready to show live captions in English (United States)")
            if not self.display_text and not self.entries:
                self.caption_stack.setCurrentWidget(self.ready_label)
            return
        try:
            self.service.start_capture(self.source.currentData())
        except RuntimeError as exc:
            self._show_error(str(exc))
            return
        self._listening = True
        self.start_button.setText("Stop listening")
        self.status_label.setText("Listening")
        self.status_label.setToolTip("Captions are being saved on this computer.")
        self.ready_label.setText("Listening for English speech…")
        if not self.display_text and not self.entries:
            self.caption_stack.setCurrentWidget(self.ready_label)
        self._save_settings()

    def _add_caption(self, source: str, text: str) -> None:
        if self._closing:
            return
        self.session_source = source
        self.display_text = text.strip()
        self._render_caption_view()
        self.caption_stack.setCurrentWidget(self.caption_box)
        if self.display_text:
            self._transcript_dirty = True

    def _save_live_transcript(self) -> None:
        if not self._transcript_dirty or self._closing:
            return
        active_entry = {
            "time": datetime.now().astimezone().isoformat(timespec="seconds"),
            "source": self.session_source,
            "text": self.service.transcript_text(),
        }
        try:
            self.store.replace_transcript([*self.entries, active_entry])
            self._transcript_dirty = False
        except OSError as exc:
            self.error_ready.emit(f"Could not save the live transcript: {exc}")

    def _render_caption_view(self) -> None:
        lines = [item.get("text", "") for item in self.entries]
        if self.display_text:
            lines.extend(part.strip() for part in re.split(r"(?<=[.!?])\s+", self.display_text) if part.strip())
            if lines and not re.search(r"[.!?][\"')\]]*$", lines[-1]):
                lines[-1] += "…"
        lines = lines[-7:]
        updated = "\n".join(lines)
        current = self.caption_box.toPlainText()
        if current != updated:
            # Most changes are revisions to the unfinished final line. Replace
            # only that tail so the caption pane does not visibly flash/reset.
            common = 0
            limit = min(len(current), len(updated))
            while common < limit and current[common] == updated[common]:
                common += 1
            last_line = updated.rfind("\n", 0, common)
            common = last_line + 1 if last_line >= 0 else 0
            qt_position = len(current[:common].encode("utf-16-le")) // 2
            cursor = QTextCursor(self.caption_box.document())
            cursor.setPosition(qt_position)
            cursor.movePosition(QTextCursor.MoveOperation.End, QTextCursor.MoveMode.KeepAnchor)
            cursor.insertText(updated[common:])
        scrollbar = self.caption_box.verticalScrollBar()
        scrollbar.setValue(scrollbar.maximum())

    def _render_recent_history(self) -> None:
        self._render_caption_view()

    def _paste_transcript(self) -> None:
        if self._settings_dialog is not None and self._settings_dialog.isVisible():
            return
        text = "\n".join(entry.get("text", "") for entry in self.entries)
        session_text = self.service.transcript_text()
        if session_text:
            text = "\n".join(filter(None, (text, session_text)))
        copy_and_paste(lambda: text)

    def _set_status(self, message: str) -> None:
        if "Ready" in message:
            self.status_label.setText("Ready")
            self.status_label.setToolTip(message)
            self.loading_progress.hide()
            self.ready_label.setText("Ready to show live captions in English (United States)")
            self.start_button.setEnabled(True)
            if self.display_text:
                self.caption_stack.setCurrentWidget(self.caption_box)
            elif self.entries:
                self.caption_stack.setCurrentWidget(self.caption_box)
            else:
                self.caption_stack.setCurrentWidget(self.ready_label)
            if self._resume_after_model_load:
                self._resume_after_model_load = False
                self._toggle_listening()
        elif "Loading" in message:
            self.status_label.setText("Loading")
            self.status_label.setToolTip(message)
            self.loading_subtitle.setText(message)
            self.loading_progress.show()
            if not self.display_text and not self.entries:
                self.caption_stack.setCurrentWidget(self.loading_page)
        else:
            self.status_label.setText(message)
            self.status_label.setToolTip(message)

    def _show_error(self, message: str) -> None:
        self.status_label.setText("Caption error")
        self.status_label.setToolTip(message)
        self.loading_progress.hide()
        if not self.display_text and not self.entries:
            self.ready_label.setText("The speech model couldn't start. Check the error message or Settings.")
            self.caption_stack.setCurrentWidget(self.ready_label)
        if not self._error_shown:
            self._error_shown = True
            QMessageBox.warning(self, "Live Caption", message)

    def closeEvent(self, event) -> None:
        self._closing = True
        self._save_timer.stop()
        self.hotkey_service.stop()
        self.service.close()
        try:
            self.store.delete_transcript()
        except OSError as exc:
            QMessageBox.warning(self, "Live Caption", f"Could not delete the saved captions: {exc}")
        event.accept()
        QApplication.quit()


def main() -> None:
    app = QApplication([])
    app.setApplicationName("Live Caption")
    app.setWindowIcon(QIcon(str(PANDA_ICON_PATH)))
    app.setQuitOnLastWindowClosed(False)
    window = MainWindow(Path(__file__).resolve().parent.parent)
    window.show()
    app.exec()
