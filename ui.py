# 桌面交互层：构建单窗口界面，把用户操作转成后台线程任务。
# 导入/删除资料调用 ingest.py，提问消费 rag.py 的流式事件。
# 主线程只更新控件，数据库与 API 均不在这里同步执行。

from __future__ import annotations

import ctypes
import sys
import traceback
from pathlib import Path
from typing import Any

from config import (
    APP_BUILD_NAME,
    APP_NAME,
    APP_VERSION,
    DEEPSEEK_API_BASE,
    DEEPSEEK_API_KEY,
    DEEPSEEK_MODEL,
    PROGRAM_DIR,
    TOP_K,
)
from PyQt5.QtCore import (
    QEasingCurve,
    QPropertyAnimation,
    QSize,
    Qt,
    QThread,
    QTimer,
    QVariantAnimation,
    pyqtSignal,
)
from PyQt5.QtGui import QColor, QFont, QIcon, QPainter, QPen, QPixmap
from PyQt5.QtWidgets import (
    QApplication,
    QFileDialog,
    QFrame,
    QGraphicsOpacityEffect,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)


class LoadFilesWorker(QThread):
    """后台读取已导入文件列表，避免首次加载向量库时卡住窗口。"""

    loaded = pyqtSignal(list)
    failed = pyqtSignal(str)

    def run(self) -> None:
        """读取 Chroma 元数据并在完成后通知界面。"""

        try:
            from ingest import list_imported_files

            self.loaded.emit(list_imported_files())
        except Exception as exc:
            self.failed.emit(f"读取资料库失败：{exc}")


class ImportWorker(QThread):
    """串行导入多个文件，并逐项回报进度和错误。"""

    progress = pyqtSignal(int, int, str)
    imported = pyqtSignal(str, int)
    failed = pyqtSignal(str, str)
    completed = pyqtSignal(list)

    def __init__(self, paths: list[str]) -> None:
        super().__init__()
        self.paths = paths

    def run(self) -> None:
        """逐个解析和写库；一个失败不会中断其余文件。"""

        total = len(self.paths)
        try:
            from ingest import ingest_file, list_imported_files
        except Exception as exc:
            self.failed.emit("加载文档组件", str(exc))
            self.completed.emit([])
            return

        for index, path in enumerate(self.paths, start=1):
            if self.isInterruptionRequested():
                return
            self.progress.emit(index, total, path)
            try:
                count = ingest_file(path)
                self.imported.emit(path, count)
            except Exception as exc:
                # 控制台启动时输出完整堆栈，避免导入错误只留在弹窗里。
                traceback.print_exc()
                self.failed.emit(path, str(exc))

        try:
            self.completed.emit(list_imported_files())
        except Exception as exc:
            self.failed.emit("刷新列表", str(exc))
            self.completed.emit([])


class DeleteWorker(QThread):
    """后台删除指定来源文件的全部向量块。"""

    completed = pyqtSignal(list, int)
    failed = pyqtSignal(str)

    def __init__(self, source_path: str) -> None:
        super().__init__()
        self.source_path = source_path

    def run(self) -> None:
        """删除后重新读取文件列表，保证界面与数据库一致。"""

        try:
            from ingest import delete_imported_file, list_imported_files

            deleted = delete_imported_file(self.source_path)
            self.completed.emit(list_imported_files(), deleted)
        except Exception as exc:
            self.failed.emit(f"删除失败：{exc}")


class ClearWorker(QThread):
    """后台清空 Chroma 集合，不触碰用户原始文档。"""

    completed = pyqtSignal(list)
    failed = pyqtSignal(str)

    def run(self) -> None:
        """清空集合后返回空的文件列表。"""

        try:
            from ingest import clear_vector_store, list_imported_files

            clear_vector_store()
            self.completed.emit(list_imported_files())
        except Exception as exc:
            self.failed.emit(f"清空资料库失败：{exc}")


class AskWorker(QThread):
    """消费 rag.ask() 的流式事件，并通过信号送回主线程。"""

    token = pyqtSignal(str)
    sources = pyqtSignal(list)
    completed = pyqtSignal(str, list)
    failed = pyqtSignal(str)

    def __init__(self, question: str, top_k: int) -> None:
        super().__init__()
        self.question = question
        self.top_k = top_k

    def run(self) -> None:
        """执行检索和模型流式请求，所有网络等待都在此线程中发生。"""

        answer_parts: list[str] = []
        latest_sources: list[dict[str, Any]] = []
        try:
            from rag import ask

            for event in ask(self.question, top_k=self.top_k):
                if self.isInterruptionRequested():
                    return
                event_type = event.get("type")
                if event_type == "sources":
                    latest_sources = event.get("sources", [])
                    self.sources.emit(latest_sources)
                elif event_type == "token":
                    text = event.get("text", "")
                    answer_parts.append(text)
                    self.token.emit(text)
                elif event_type == "done":
                    self.completed.emit(
                        event.get("answer", "".join(answer_parts)),
                        event.get("sources", latest_sources),
                    )
                    return
                elif event_type == "error":
                    self.failed.emit(event.get("message", "未知错误"))
                    return
            self.completed.emit("".join(answer_parts), latest_sources)
        except Exception as exc:
            self.failed.emit(f"问答线程异常：{exc}")


class ChatInput(QPlainTextEdit):
    """支持 Enter 发送、Shift+Enter 换行的聊天输入框。"""

    submit_requested = pyqtSignal()

    def __init__(self) -> None:
        super().__init__()
        self._border_color = QColor("#E5E5E5")
        self._border_animation = QVariantAnimation(self)
        self._border_animation.setDuration(150)
        self._border_animation.setEasingCurve(QEasingCurve.OutCubic)
        self._border_animation.valueChanged.connect(self._set_animated_border)

    def _set_animated_border(self, color: QColor) -> None:
        """用 150ms 颜色插值模拟输入框聚焦边框过渡。"""

        self._border_color = QColor(color)
        self.setStyleSheet(
            "QPlainTextEdit#chatInput { "
            f"border: 1px solid {self._border_color.name()};"
            " }"
        )

    def _animate_border_to(self, color: str) -> None:
        """从当前颜色平滑过渡到目标边框色。"""

        self._border_animation.stop()
        self._border_animation.setStartValue(self._border_color)
        self._border_animation.setEndValue(QColor(color))
        self._border_animation.start()

    def focusInEvent(self, event: Any) -> None:
        """聚焦时将细边框滑入低饱和主色。"""

        super().focusInEvent(event)
        self._animate_border_to("#3B6EF5")

    def focusOutEvent(self, event: Any) -> None:
        """失焦时恢复中性灰边框。"""

        super().focusOutEvent(event)
        self._animate_border_to("#E5E5E5")

    def keyPressEvent(self, event: Any) -> None:
        """拦截单独 Enter，保留 Shift+Enter 的多行输入行为。"""

        if event.key() in (Qt.Key_Return, Qt.Key_Enter):
            if event.modifiers() & Qt.ShiftModifier:
                super().keyPressEvent(event)
            else:
                self.submit_requested.emit()
                event.accept()
            return
        super().keyPressEvent(event)


class LoadingDotsLabel(QLabel):
    """用克制的三点循环表示回答生成状态。"""

    def __init__(self) -> None:
        super().__init__("正在回答")
        self._dot_count = 0
        self._timer = QTimer(self)
        self._timer.setInterval(360)
        self._timer.timeout.connect(self._tick)

    def _tick(self) -> None:
        """循环显示一个、两个或三个点。"""

        self._dot_count = (self._dot_count % 3) + 1
        self.setText("正在回答" + "." * self._dot_count)

    def start(self) -> None:
        """启动加载动画并显示标签。"""

        self._dot_count = 0
        self.setText("正在回答.")
        self.show()
        self._timer.start()

    def stop(self) -> None:
        """停止动画并隐藏加载标签。"""

        self._timer.stop()
        self.hide()


class MessageView(QWidget):
    """一条聊天气泡，包含内容、生成状态和可选引用标签。"""

    def __init__(self, role: str, text: str = "") -> None:
        super().__init__()
        self.role = role
        self._content = text

        outer = QHBoxLayout(self)
        outer.setContentsMargins(0, 4, 0, 4)
        outer.setSpacing(0)

        self.bubble = QFrame()
        self.bubble.setObjectName("bubble")
        self.bubble.setProperty("role", role)
        self.bubble.setMaximumWidth(620)
        self.bubble.setSizePolicy(QSizePolicy.Maximum, QSizePolicy.Minimum)

        bubble_layout = QVBoxLayout(self.bubble)
        bubble_layout.setContentsMargins(16, 12, 16, 12)
        bubble_layout.setSpacing(7)

        self.status_label = LoadingDotsLabel()
        self.status_label.setObjectName("streamStatus")

        self.content_label = QLabel()
        self.content_label.setObjectName("messageText")
        self.content_label.setProperty("role", role)
        self.content_label.setTextFormat(Qt.PlainText)
        self.content_label.setText(text)
        self.content_label.setWordWrap(True)
        self.content_label.setTextInteractionFlags(
            Qt.TextSelectableByMouse | Qt.LinksAccessibleByMouse
        )

        self.source_box = QWidget()
        self.source_layout = QVBoxLayout(self.source_box)
        self.source_layout.setContentsMargins(0, 4, 0, 0)
        self.source_layout.setSpacing(5)
        self.source_title = QLabel("引用来源")
        self.source_title.setObjectName("sourceTitle")
        self.source_layout.addWidget(self.source_title)
        self.source_box.setVisible(False)

        if role == "assistant":
            bubble_layout.addWidget(self.status_label)
            self.status_label.start()
        bubble_layout.addWidget(self.content_label)
        bubble_layout.addWidget(self.source_box)

        if role == "user":
            outer.addStretch(1)
            outer.addWidget(self.bubble)
        else:
            outer.addWidget(self.bubble)
            outer.addStretch(1)

        # 仅保留回答淡入，不使用重阴影或装饰性动画。
        self._opacity_effect = QGraphicsOpacityEffect(self)
        self._opacity_effect.setOpacity(0.0)
        self.setGraphicsEffect(self._opacity_effect)
        self._fade_animation = QPropertyAnimation(self._opacity_effect, b"opacity", self)
        self._fade_animation.setDuration(180)
        self._fade_animation.setStartValue(0.0)
        self._fade_animation.setEndValue(1.0)
        self._fade_animation.setEasingCurve(QEasingCurve.OutCubic)
        QTimer.singleShot(0, self._fade_animation.start)

    def set_bubble_max_width(self, width: int) -> None:
        """按聊天区宽度的约 75% 调整气泡最大宽度。"""

        self.bubble.setMaximumWidth(max(360, width))

    def append_text(self, text: str) -> None:
        """追加一个流式文本片段，避免每收到一个字就重建气泡。"""

        self._content += text
        self.content_label.setText(self._content)

    def set_sources(self, sources: list[dict[str, Any]]) -> None:
        """在气泡下方生成“文件 · 页码 · 章节”小型标签。"""

        while self.source_layout.count() > 1:
            item = self.source_layout.takeAt(1)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()

        if not sources:
            self.source_box.setVisible(False)
            return

        for source in sources:
            file_name = str(source.get("file_name", "未知文件"))
            page = source.get("page", "未知")
            chapter = str(source.get("chapter", "未识别章节"))
            if len(file_name) > 28:
                file_name = file_name[:28] + "…"
            if len(chapter) > 28:
                chapter = chapter[:28] + "…"
            tag = QLabel()
            tag.setObjectName("sourceTag")
            tag.setWordWrap(True)
            tag.setTextFormat(Qt.PlainText)
            tag.setText(f"{file_name} · 第{page}页 · {chapter}")
            tag.setToolTip(
                f"{source.get('file_name', '未知文件')}\n"
                f"第{page}页 · {source.get('chapter', '未识别章节')}\n"
                f"检索距离：{source.get('distance', '未知')}"
            )
            self.source_layout.addWidget(tag)
        self.source_box.setVisible(True)

    def finish(self, answer: str, sources: list[dict[str, Any]]) -> None:
        """结束回答，校正最终文本并展示引用来源。"""

        self._content = answer
        self.content_label.setText(answer)
        self.status_label.stop()
        self.set_sources(sources)

    def fail(self, message: str) -> None:
        """把错误显示在 AI 气泡中，避免主界面弹出很多阻塞对话框。"""

        self.status_label.stop()
        partial = self._content.strip()
        if partial:
            self._content = f"{partial}\n\n[生成中断] {message}"
        else:
            self._content = f"回答失败：{message}"
        self.content_label.setText(self._content)
        self.content_label.setProperty("error", True)
        self.content_label.style().unpolish(self.content_label)
        self.content_label.style().polish(self.content_label)


class FileRow(QFrame):
    """文档列表中的一行，包含文件类型、名称、块数和删除按钮。"""

    delete_requested = pyqtSignal(str)

    def __init__(self, file_info: dict[str, Any]) -> None:
        super().__init__()
        self.source_path = str(file_info.get("source_path", ""))
        self.setObjectName("fileRow")

        layout = QHBoxLayout(self)
        layout.setContentsMargins(10, 8, 8, 8)
        layout.setSpacing(10)

        suffix = self.source_path.rsplit(".", 1)[-1].upper()[:4] or "DOC"
        type_label = QLabel(suffix)
        type_label.setObjectName("fileType")
        type_label.setAlignment(Qt.AlignCenter)
        type_label.setFixedSize(40, 40)

        text_box = QVBoxLayout()
        text_box.setSpacing(2)
        name_label = QLabel(str(file_info.get("file_name", "未知文件")))
        name_label.setObjectName("fileName")
        name_label.setTextFormat(Qt.PlainText)
        name_label.setToolTip(self.source_path)
        meta_label = QLabel(f"{file_info.get('chunk_count', 0)} 个文本块")
        meta_label.setObjectName("fileMeta")
        text_box.addWidget(name_label)
        text_box.addWidget(meta_label)

        delete_button = QPushButton("×")
        delete_button.setObjectName("iconButton")
        delete_button.setFixedSize(30, 30)
        delete_button.setToolTip("从资料库中删除")
        delete_button.setCursor(Qt.PointingHandCursor)
        delete_button.clicked.connect(
            lambda: self.delete_requested.emit(self.source_path)
        )

        layout.addWidget(type_label)
        layout.addLayout(text_box, 1)
        layout.addWidget(delete_button)


class MainWindow(QMainWindow):
    """应用主窗口，协调文档管理、聊天气泡和后台任务。"""

    def __init__(self) -> None:
        super().__init__()
        self.active_worker: QThread | None = None
        self.current_assistant: MessageView | None = None
        self.pending_sources: list[dict[str, Any]] = []
        self.busy = False
        self.import_errors: list[str] = []
        self.message_views: list[MessageView] = []

        self.setWindowTitle(APP_NAME)
        self.setMinimumSize(980, 650)
        self.resize(1220, 790)
        self._build_ui()
        self._apply_styles()
        self._center_window()

        self.scroll_timer = QTimer(self)
        self.scroll_timer.setSingleShot(True)
        self.scroll_timer.setInterval(25)
        self.scroll_timer.timeout.connect(self._scroll_to_bottom)

        self._set_busy(True, "正在加载资料库…")
        QTimer.singleShot(80, self._load_files)

    def _build_ui(self) -> None:
        """创建顶部状态栏、左侧资料库、右侧聊天区和底部输入框。"""

        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(24, 20, 24, 24)
        root.setSpacing(16)

        header = QFrame()
        header.setObjectName("headerCard")
        header_layout = QHBoxLayout(header)
        header_layout.setContentsMargins(4, 4, 4, 4)
        header_layout.setSpacing(14)

        logo = QLabel()
        logo.setPixmap(create_app_icon().pixmap(40, 40))
        logo.setFixedSize(40, 40)

        title_box = QVBoxLayout()
        title_box.setSpacing(3)
        title = QLabel("工业设备技术文档助手")
        title.setObjectName("appTitle")
        subtitle = QLabel(f"IndustrialDocQA · v{APP_VERSION} · 本地可追溯问答")
        subtitle.setObjectName("appSubtitle")
        title_box.addWidget(title)
        title_box.addWidget(subtitle)

        self.docs_pill = QLabel("已导入 0 个文档")
        self.docs_pill.setObjectName("statusPill")
        self.model_pill = QLabel(f"模型 · {DEEPSEEK_MODEL}")
        self.model_pill.setObjectName("statusPill")
        self.api_pill = QLabel("API Key 未配置")
        self.api_pill.setObjectName("statusPill")
        self._set_pill(self.model_pill, f"模型 · {DEEPSEEK_MODEL}", "neutral")
        self._set_pill(
            self.api_pill,
            "API Key 就绪" if DEEPSEEK_API_KEY else "API Key 未配置",
            "neutral",
        )
        self.api_pill.setToolTip(f"接口：{DEEPSEEK_API_BASE}")

        header_layout.addWidget(logo)
        header_layout.addLayout(title_box)
        header_layout.addStretch(1)
        header_layout.addWidget(self.docs_pill)
        header_layout.addWidget(self.model_pill)
        header_layout.addWidget(self.api_pill)

        body = QHBoxLayout()
        body.setSpacing(16)

        left_card = QFrame()
        left_card.setObjectName("card")
        left_card.setMinimumWidth(282)
        left_card.setMaximumWidth(326)
        left_layout = QVBoxLayout(left_card)
        left_layout.setContentsMargins(20, 20, 20, 18)
        left_layout.setSpacing(14)

        library_title = QLabel("文档库")
        library_title.setObjectName("sectionTitle")
        library_hint = QLabel("导入 PDF 或 TXT，建立本地可检索索引")
        library_hint.setObjectName("sectionHint")

        self.import_button = QPushButton("＋  导入文档")
        self.import_button.setObjectName("primaryButton")
        self.import_button.setMinimumHeight(40)
        self.import_button.setCursor(Qt.PointingHandCursor)
        self.import_button.clicked.connect(self._choose_files)

        self.import_status = QLabel("资料仅保存在本机")
        self.import_status.setObjectName("inlineStatus")
        self.import_status.setWordWrap(True)
        self.import_status.setTextFormat(Qt.PlainText)

        self.file_list = QListWidget()
        self.file_list.setObjectName("fileList")
        self.file_list.setSpacing(6)
        self.file_list.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)

        self.empty_files_label = QLabel("还没有资料\n先导入一份设备手册开始吧")
        self.empty_files_label.setObjectName("emptyLibrary")
        self.empty_files_label.setAlignment(Qt.AlignCenter)
        self.empty_files_label.setWordWrap(True)

        left_layout.addWidget(library_title)
        left_layout.addWidget(library_hint)
        left_layout.addWidget(self.import_button)
        left_layout.addWidget(self.import_status)
        left_layout.addWidget(self.empty_files_label)
        left_layout.addWidget(self.file_list, 1)

        left_note = QLabel("删除索引不会删除磁盘上的原始文件")
        left_note.setObjectName("sectionHint")
        left_note.setWordWrap(True)
        self.clear_button = QPushButton("清空资料库")
        self.clear_button.setObjectName("dangerButton")
        self.clear_button.setMinimumHeight(34)
        self.clear_button.setCursor(Qt.PointingHandCursor)
        self.clear_button.clicked.connect(self._clear_library)
        left_layout.addWidget(left_note)
        left_layout.addWidget(self.clear_button)

        chat_card = QFrame()
        chat_card.setObjectName("chatCard")
        chat_layout = QVBoxLayout(chat_card)
        chat_layout.setContentsMargins(0, 0, 0, 0)
        chat_layout.setSpacing(0)

        chat_header = QFrame()
        chat_header.setObjectName("chatHeader")
        chat_header_layout = QHBoxLayout(chat_header)
        chat_header_layout.setContentsMargins(20, 16, 20, 16)

        chat_title_box = QVBoxLayout()
        chat_title_box.setSpacing(3)
        chat_title = QLabel("智能问答")
        chat_title.setObjectName("sectionTitle")
        chat_hint = QLabel("回答只依据已导入的技术资料")
        chat_hint.setObjectName("sectionHint")
        chat_title_box.addWidget(chat_title)
        chat_title_box.addWidget(chat_hint)

        top_k_label = QLabel(f"TOP_K · {TOP_K}")
        top_k_label.setObjectName("subtlePill")
        chat_header_layout.addLayout(chat_title_box)
        chat_header_layout.addStretch(1)
        chat_header_layout.addWidget(top_k_label)

        self.scroll_area = QScrollArea()
        self.scroll_area.setWidgetResizable(True)
        self.scroll_area.setFrameShape(QFrame.NoFrame)
        self.scroll_area.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.chat_content = QWidget()
        self.chat_content.setObjectName("chatContent")
        self.chat_layout = QVBoxLayout(self.chat_content)
        self.chat_layout.setContentsMargins(24, 20, 24, 20)
        self.chat_layout.setSpacing(8)
        self.chat_layout.setAlignment(Qt.AlignTop)
        self.scroll_area.setWidget(self.chat_content)

        composer = QFrame()
        composer.setObjectName("composer")
        composer_layout = QHBoxLayout(composer)
        composer_layout.setContentsMargins(14, 12, 14, 14)
        composer_layout.setSpacing(12)

        self.input_box = ChatInput()
        self.input_box.setObjectName("chatInput")
        self.input_box.setPlaceholderText("输入设备问题，Enter 发送，Shift+Enter 换行")
        self.input_box.setMinimumHeight(50)
        self.input_box.setMaximumHeight(112)
        self.input_box.submit_requested.connect(self._send_question)

        self.send_button = QPushButton("发送")
        self.send_button.setObjectName("sendButton")
        self.send_button.setFixedSize(84, 40)
        self.send_button.setCursor(Qt.PointingHandCursor)
        self.send_button.clicked.connect(self._send_question)

        composer_layout.addWidget(self.input_box, 1)
        composer_layout.addWidget(self.send_button)

        chat_layout.addWidget(chat_header)
        chat_layout.addWidget(self.scroll_area, 1)
        chat_layout.addWidget(composer)

        body.addWidget(left_card)
        body.addWidget(chat_card, 1)
        root.addWidget(header)
        root.addLayout(body, 1)

        self._add_message(
            "assistant",
            "你好，请先在左侧导入 PDF 或 TXT。回答时会附上文件名、页码和章节；"
            "资料中没有的信息不会凭空补充。",
        )

    def _apply_styles(self) -> None:
        """应用浅色现代的 QSS 视觉方案。"""

        self.setStyleSheet(
            """
            QMainWindow {
                background: #FAFAFA;
            }
            QWidget {
                color: #1A1A1A;
                font-family: "Microsoft YaHei UI", "Microsoft YaHei";
                font-size: 10.5pt;
            }
            QFrame#headerCard {
                background: transparent;
                border: none;
            }
            QFrame#card, QFrame#chatCard {
                background: #FFFFFF;
                border: 1px solid #E5E5E5;
                border-radius: 8px;
            }
            QFrame#chatHeader {
                background: #FFFFFF;
                border: none;
                border-bottom: 1px solid #E5E5E5;
                border-top-left-radius: 8px;
                border-top-right-radius: 8px;
            }
            QLabel#appTitle {
                color: #1A1A1A;
                font-size: 16pt;
                font-weight: 600;
            }
            QLabel#appSubtitle, QLabel#sectionHint, QLabel#fileMeta,
            QLabel#inlineStatus {
                color: #8A8A8A;
                font-size: 9pt;
            }
            QLabel#sectionTitle {
                color: #1A1A1A;
                font-size: 11.5pt;
                font-weight: 600;
            }
            QLabel#statusPill {
                background: #F7F7F7;
                color: #8A8A8A;
                border: 1px solid #EEEEEE;
                border-radius: 10px;
                padding: 4px 8px;
                font-size: 9pt;
            }
            QLabel#subtlePill {
                background: #F7F7F7;
                color: #8A8A8A;
                border: 1px solid #EEEEEE;
                border-radius: 9px;
                padding: 3px 7px;
                font-size: 9pt;
            }
            QPushButton#primaryButton, QPushButton#sendButton {
                background: #3B6EF5;
                color: #FFFFFF;
                border: none;
                border-radius: 7px;
                padding: 8px 14px;
                font-size: 10pt;
                font-weight: 600;
            }
            QPushButton#primaryButton:hover, QPushButton#sendButton:hover {
                background: #3565E3;
            }
            QPushButton#primaryButton:pressed, QPushButton#sendButton:pressed {
                background: #2E5BD1;
            }
            QPushButton#primaryButton:disabled, QPushButton#sendButton:disabled {
                background: #F1F1F1;
                color: #B0B0B0;
            }
            QPushButton#dangerButton {
                background: #FFFFFF;
                color: #6B6B6B;
                border: 1px solid #E5E5E5;
                border-radius: 7px;
                padding: 6px 11px;
                font-size: 9.5pt;
            }
            QPushButton#dangerButton:hover {
                background: #F7F7F7;
                color: #1A1A1A;
            }
            QPushButton#dangerButton:disabled {
                color: #B8B8B8;
                background: #FAFAFA;
            }
            QPushButton#iconButton {
                background: transparent;
                border: none;
                border-radius: 6px;
                color: #A0A0A0;
                font-size: 20px;
            }
            QPushButton#iconButton:hover {
                background: #F4F4F4;
                color: #4A4A4A;
            }
            QListWidget#fileList {
                background: transparent;
                border: none;
                outline: none;
            }
            QListWidget#fileList::item {
                background: transparent;
                border: none;
            }
            QFrame#fileRow {
                background: #FFFFFF;
                border: 1px solid #EEEEEE;
                border-radius: 8px;
            }
            QLabel#fileType {
                background: #F3F5FA;
                color: #3B6EF5;
                border-radius: 6px;
                font-size: 9pt;
                font-weight: 600;
            }
            QLabel#fileName {
                color: #1A1A1A;
                font-size: 10pt;
                font-weight: 600;
            }
            QLabel#emptyLibrary {
                background: #FCFCFC;
                color: #8A8A8A;
                border: 1px dashed #E5E5E5;
                border-radius: 8px;
                padding: 30px 14px;
                font-size: 9.5pt;
            }
            QWidget#chatContent {
                background: #FFFFFF;
            }
            QFrame#bubble[role="assistant"] {
                background: #FFFFFF;
                border: 1px solid #E5E5E5;
                border-radius: 12px;
            }
            QFrame#bubble[role="user"] {
                background: #EEF3FF;
                border: 1px solid #E3EAFB;
                border-radius: 12px;
            }
            QLabel#messageText[role="assistant"] {
                color: #1A1A1A;
                font-size: 10.5pt;
                font-weight: 400;
            }
            QLabel#messageText[role="user"] {
                color: #1A1A1A;
                font-size: 10.5pt;
                font-weight: 400;
            }
            QLabel#messageText[error="true"] {
                color: #A64242;
            }
            QLabel#streamStatus {
                color: #3B6EF5;
                font-size: 9pt;
                font-weight: 500;
            }
            QLabel#sourceTitle {
                color: #9A9A9A;
                font-size: 9pt;
                font-weight: 400;
            }
            QLabel#sourceTag {
                background: #F5F5F5;
                color: #6B6B6B;
                border: 1px solid #ECECEC;
                border-radius: 9px;
                padding: 3px 7px;
                font-size: 9pt;
            }
            QFrame#composer {
                background: #FFFFFF;
                border: none;
                border-top: 1px solid #E5E5E5;
                border-bottom-left-radius: 8px;
                border-bottom-right-radius: 8px;
            }
            QPlainTextEdit#chatInput {
                background: #FFFFFF;
                color: #1A1A1A;
                border: 1px solid #E5E5E5;
                border-radius: 8px;
                padding: 10px 12px;
                selection-background-color: #DDE7FF;
            }
            QPlainTextEdit#chatInput:focus {
                background: #FFFFFF;
            }
            QScrollArea {
                background: transparent;
                border: none;
            }
            QScrollBar:vertical {
                background: transparent;
                width: 6px;
                margin: 2px;
            }
            QScrollBar::handle:vertical {
                background: #DADADA;
                min-height: 24px;
                border-radius: 3px;
            }
            QScrollBar::handle:vertical:hover {
                background: #BDBDBD;
            }
            QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {
                height: 0px;
            }
            QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {
                background: transparent;
            }
            QToolTip {
                background: #FFFFFF;
                color: #1A1A1A;
                border: 1px solid #E5E5E5;
                padding: 4px 6px;
                font-size: 9pt;
            }
            """
        )

    def _center_window(self) -> None:
        """根据当前屏幕尺寸将窗口放到桌面中央。"""

        screen = QApplication.primaryScreen()
        if screen is None:
            return
        available = screen.availableGeometry()
        frame = self.frameGeometry()
        frame.moveCenter(available.center())
        self.move(frame.topLeft())

    def showEvent(self, event: Any) -> None:
        """窗口显示后启用 Windows 11 原生圆角，不改变窗口交互逻辑。"""

        super().showEvent(event)
        enable_rounded_window(self)
        QTimer.singleShot(0, self._update_bubble_widths)

    def resizeEvent(self, event: Any) -> None:
        """窗口尺寸变化时同步聊天气泡的 75% 最大宽度。"""

        super().resizeEvent(event)
        if hasattr(self, "scroll_area"):
            QTimer.singleShot(0, self._update_bubble_widths)

    def _update_bubble_widths(self) -> None:
        """根据聊天视口宽度约束所有用户和 AI 气泡。"""

        available = self.scroll_area.viewport().width() - 56
        max_width = max(360, int(available * 0.75))
        for message in self.message_views:
            message.set_bubble_max_width(max_width)

    def _set_pill(self, label: QLabel, text: str, tone: str) -> None:
        """更新状态胶囊文字和颜色，并让 QSS 属性立即重新生效。"""

        label.setText(text)
        label.setProperty("tone", tone)
        label.style().unpolish(label)
        label.style().polish(label)

    def _load_files(self) -> None:
        """启动后台任务读取已导入文件。"""

        worker = LoadFilesWorker()
        worker.loaded.connect(self._files_loaded)
        worker.failed.connect(self._show_library_error)
        self._start_worker(worker)

    def _files_loaded(self, files: list[dict[str, Any]]) -> None:
        """刷新左侧文档列表并更新文件数量状态。"""

        self._update_file_list(files)
        self._set_busy(False, "资料库已就绪")

    def _show_library_error(self, message: str) -> None:
        """在左侧内联显示资料库错误，并恢复界面操作。"""

        self._set_busy(False, "资料库加载失败")
        self.import_status.setText(message)

    def _update_file_list(self, files: list[dict[str, Any]]) -> None:
        """重建文件列表、空状态和顶部文档数量。"""

        self.file_list.clear()
        for file_info in files:
            item = QListWidgetItem()
            item.setSizeHint(QSize(0, 66))
            row = FileRow(file_info)
            row.delete_requested.connect(self._confirm_delete)
            self.file_list.addItem(item)
            self.file_list.setItemWidget(item, row)

        has_files = bool(files)
        self.file_list.setVisible(has_files)
        self.empty_files_label.setVisible(not has_files)
        self.docs_pill.setText(f"已导入 {len(files)} 个文档")
        self.clear_button.setEnabled(has_files and not self.busy)
        self._set_pill(self.docs_pill, f"已导入 {len(files)} 个文档", "ok" if has_files else "neutral")

    def _choose_files(self) -> None:
        """打开多选文件对话框，并把导入任务交给 QThread。"""

        paths, _ = QFileDialog.getOpenFileNames(
            self,
            "导入设备技术文档",
            "",
            "技术文档 (*.pdf *.txt);;PDF (*.pdf);;TXT (*.txt)",
        )
        if not paths:
            return

        self.import_errors.clear()
        self._set_busy(True, "正在导入文档…")
        worker = ImportWorker(paths)
        worker.progress.connect(self._import_progress)
        worker.imported.connect(self._file_imported)
        worker.failed.connect(self._file_import_failed)
        worker.completed.connect(self._import_completed)
        self._start_worker(worker)

    def _import_progress(self, current: int, total: int, path: str) -> None:
        """显示当前正在处理的文件，让长 PDF 导入过程有明确反馈。"""

        name = path.replace("\\", "/").rsplit("/", 1)[-1]
        self.import_status.setText(f"正在处理 {current}/{total}：{name}")

    def _file_imported(self, path: str, count: int) -> None:
        """记录单个文件成功导入的 chunk 数。"""

        name = path.replace("\\", "/").rsplit("/", 1)[-1]
        self.import_status.setText(f"{name} 已写入 {count} 个文本块")

    def _file_import_failed(self, path: str, message: str) -> None:
        """收集单文件错误，完成后统一提示。"""

        name = path.replace("\\", "/").rsplit("/", 1)[-1]
        self.import_errors.append(f"{name}：{message}")

    def _import_completed(self, files: list[dict[str, Any]]) -> None:
        """导入结束刷新列表，并一次性展示失败摘要。"""

        self._update_file_list(files)
        self._set_busy(False, "资料库已更新")
        if self.import_errors:
            QMessageBox.warning(
                self,
                "部分文件导入失败",
                "\n\n".join(self.import_errors[:5]),
            )
        elif files:
            self.import_status.setText("导入完成，可立即开始提问")

    def _confirm_delete(self, source_path: str) -> None:
        """确认后删除一个文件的索引。"""

        answer = QMessageBox.question(
            self,
            "删除文档索引",
            "确定从资料库删除这个文件吗？\n原始 PDF/TXT 不会被删除。",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No,
        )
        if answer != QMessageBox.Yes:
            return

        self._set_busy(True, "正在删除文档…")
        worker = DeleteWorker(source_path)
        worker.completed.connect(self._delete_completed)
        worker.failed.connect(self._operation_failed)
        self._start_worker(worker)

    def _delete_completed(self, files: list[dict[str, Any]], deleted: int) -> None:
        """删除完成时刷新列表并显示删除块数。"""

        self._update_file_list(files)
        self._set_busy(False, f"已删除 {deleted} 个文本块")

    def _clear_library(self) -> None:
        """二次确认后清空整个向量集合。"""

        answer = QMessageBox.warning(
            self,
            "清空资料库",
            "将删除所有已建立的文档索引。\n原始文件不会被删除，是否继续？",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No,
        )
        if answer != QMessageBox.Yes:
            return

        self._set_busy(True, "正在清空资料库…")
        worker = ClearWorker()
        worker.completed.connect(self._clear_completed)
        worker.failed.connect(self._operation_failed)
        self._start_worker(worker)

    def _clear_completed(self, files: list[dict[str, Any]]) -> None:
        """清空成功后更新为空资料库。"""

        self._update_file_list(files)
        self._set_busy(False, "资料库已清空")

    def _operation_failed(self, message: str) -> None:
        """处理删除或清空失败，并恢复界面操作。"""

        self._set_busy(False, "操作失败")
        QMessageBox.critical(self, "操作失败", message)

    def _send_question(self) -> None:
        """添加用户气泡、AI 占位气泡并启动后台流式问答。"""

        question = self.input_box.toPlainText().strip()
        if not question or self.busy:
            return

        self.input_box.clear()
        self._add_message("user", question)
        self.current_assistant = self._add_message("assistant", "")
        self.pending_sources = []
        self._set_busy(True, "正在检索资料并生成回答…")

        worker = AskWorker(question, TOP_K)
        worker.sources.connect(self._question_sources)
        worker.token.connect(self._question_token)
        worker.completed.connect(self._question_completed)
        worker.failed.connect(self._question_failed)
        self._start_worker(worker)

    def _question_sources(self, sources: list[dict[str, Any]]) -> None:
        """暂存引用，等正文完成后与气泡一起展示。"""

        self.pending_sources = sources

    def _question_token(self, text: str) -> None:
        """收到流式文本片段时立即更新当前 AI 气泡。"""

        if self.current_assistant is not None:
            self.current_assistant.append_text(text)
            # 高频 token 到达时只保留一个待执行滚动，避免反复重置计时器。
            if not self.scroll_timer.isActive():
                self.scroll_timer.start()

    def _question_completed(self, answer: str, sources: list[dict[str, Any]]) -> None:
        """完成流式回答，显示最终文本与来源标签。"""

        if self.current_assistant is not None:
            self.current_assistant.finish(answer, sources)
        self._set_busy(False, "回答完成")
        self._scroll_to_bottom()

    def _question_failed(self, message: str) -> None:
        """在 AI 气泡中展示可操作错误，不阻塞主窗口。"""

        if self.current_assistant is not None:
            self.current_assistant.fail(message)
        self._set_busy(False, "回答失败")
        self._scroll_to_bottom()

    def _add_message(self, role: str, text: str) -> MessageView:
        """向聊天区域添加一条消息并滚动到底部。"""

        message = MessageView(role, text)
        self.message_views.append(message)
        self.chat_layout.addWidget(message)
        QTimer.singleShot(0, self._update_bubble_widths)
        QTimer.singleShot(0, self._scroll_to_bottom)
        return message

    def _set_busy(self, busy: bool, status: str | None = None) -> None:
        """统一控制忙碌状态，避免同时导入、删除和提问。"""

        self.busy = busy
        self.import_button.setEnabled(not busy)
        self.file_list.setEnabled(not busy)
        self.input_box.setEnabled(not busy)
        self.send_button.setEnabled(not busy)
        self.clear_button.setEnabled(not busy and self.file_list.count() > 0)
        if busy:
            self.input_box.setPlaceholderText("正在处理，请稍候…")
        else:
            self.input_box.setPlaceholderText("输入设备问题，Enter 发送，Shift+Enter 换行")
            self.input_box.setFocus()
        if status:
            self.import_status.setText(status)

    def _scroll_to_bottom(self) -> None:
        """把聊天滚动条移动到底部，适用于流式回答持续增长的情况。"""

        bar = self.scroll_area.verticalScrollBar()
        bar.setValue(bar.maximum())

    def _start_worker(self, worker: QThread) -> None:
        """保存线程引用并连接统一清理逻辑，防止 QThread 被提前回收。"""

        if self.active_worker is not None and self.active_worker.isRunning():
            QMessageBox.information(self, "请稍候", "当前任务尚未结束。")
            worker.deleteLater()
            return

        self.active_worker = worker
        worker.finished.connect(self._worker_finished)
        worker.start()

    def _worker_finished(self) -> None:
        """后台线程退出后释放引用，允许下一次操作创建新线程。"""

        worker = self.sender()
        if worker is self.active_worker:
            self.active_worker = None
        if worker is not None:
            worker.deleteLater()

    def closeEvent(self, event: Any) -> None:
        """问答或导入进行中阻止直接关闭，避免销毁仍在运行的 QThread。"""

        if self.active_worker is not None and self.active_worker.isRunning():
            QMessageBox.information(
                self,
                "任务进行中",
                "请等待当前导入或回答结束后再关闭程序。",
            )
            event.ignore()
            return
        event.accept()


def enable_rounded_window(window: QMainWindow) -> None:
    """调用 Windows DWM 将原生窗口角设置为首选圆角。

    该操作只影响窗口外观，不改变标题栏、拖动、缩放或关闭行为；
    非 Windows 11 环境会安全忽略。
    """

    if sys.platform != "win32":
        return
    try:
        preference = ctypes.c_int(2)  # DWMWCP_ROUND
        ctypes.windll.dwmapi.DwmSetWindowAttribute(
            int(window.winId()),
            33,  # DWMWA_WINDOW_CORNER_PREFERENCE
            ctypes.byref(preference),
            ctypes.sizeof(preference),
        )
    except Exception:
        return


def create_app_icon() -> QIcon:
    """加载打包图标，或在源码环境绘制同一套极简备用图标。"""

    resource_dir = Path(getattr(sys, "_MEIPASS", PROGRAM_DIR))
    icon_path = resource_dir / "app.ico"
    if icon_path.is_file():
        return QIcon(str(icon_path))

    pixmap = QPixmap(64, 64)
    pixmap.fill(Qt.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.Antialiasing)
    painter.setPen(QPen(QColor("#E5E5E5"), 1.5))
    painter.setBrush(QColor("#FFFFFF"))
    painter.drawRoundedRect(3, 3, 58, 58, 14, 14)

    painter.setPen(Qt.NoPen)
    painter.setBrush(QColor("#3B6EF5"))
    painter.drawRoundedRect(18, 16, 28, 32, 7, 7)
    painter.setBrush(QColor("#FFFFFF"))
    painter.drawRoundedRect(24, 23, 16, 2, 1, 1)
    painter.drawRoundedRect(24, 29, 11, 2, 1, 1)
    painter.drawRoundedRect(24, 35, 14, 2, 1, 1)
    painter.end()
    return QIcon(pixmap)


def run_app() -> int:
    """创建 QApplication、主窗口并进入 Qt 事件循环。"""

    QApplication.setAttribute(Qt.AA_EnableHighDpiScaling, True)
    QApplication.setAttribute(Qt.AA_UseHighDpiPixmaps, True)
    app = QApplication([])
    app.setApplicationName(APP_NAME)
    app.setApplicationVersion(APP_VERSION)
    app.setOrganizationName(APP_BUILD_NAME)
    app.setFont(QFont("Microsoft YaHei UI", 10))
    app.setWindowIcon(create_app_icon())

    window = MainWindow()
    window.setWindowIcon(app.windowIcon())
    window.show()

    if not DEEPSEEK_API_KEY:
        QTimer.singleShot(
            700,
            lambda: QMessageBox.information(
                window,
                "需要配置 API Key",
                "尚未配置 DEEPSEEK_API_KEY。\n"
                "程序可以导入文档，但无法生成 DeepSeek 回答。\n\n"
                "请把 .env.example 复制为 .env，填写密钥后重启。",
            ),
        )

    return app.exec_()
