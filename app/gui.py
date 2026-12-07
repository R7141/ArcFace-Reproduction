"""Tkinter GUI for the ArcFace recognition demo (Stage C5)."""

from __future__ import annotations

import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from typing import Any, Callable

from PIL import Image, ImageTk, UnidentifiedImageError

from .config import AppConfig, load_config
from .controller import (
    ImageAnalysis,
    IdentitySummary,
    RecognitionController,
    RegistrationResult,
    SystemStatus,
)
from .errors import ConfigError, configure_logging, friendly_error
from .worker import BackgroundWorker, WorkerEvent

__all__ = ["FaceRecognitionApp", "main"]


class FaceRecognitionApp:
    """Main Tkinter window; all business work is delegated to the controller."""

    def __init__(
        self,
        root: tk.Tk,
        *,
        controller: RecognitionController | None = None,
        initial_config: AppConfig | None = None,
        logger: Any | None = None,
    ) -> None:
        self.root = root
        self.controller = controller or RecognitionController()
        self.logger = logger or configure_logging()
        self._busy = False
        self._configured = False
        self._closing = False
        self._closed = False
        self._worker_finished = False
        self._pending: dict[int, Callable[[Any], None]] = {}
        self._preview_images: dict[str, Any] = {}
        self._action_buttons: list[ttk.Button] = []

        self.root.title("ArcFace 人脸识别系统（C5）")
        self.root.geometry("1120x780")
        self.root.minsize(900, 640)
        self._build_variables(initial_config)
        self._build_ui()
        self._refresh_action_buttons()
        self._worker = BackgroundWorker(logger=self.logger)
        self._worker.wait_started(1.0)
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        self._poll_after_id = self.root.after(100, self._poll_queue)

    # ------------------------------------------------------------------
    # variables / UI scaffolding
    # ------------------------------------------------------------------
    def _build_variables(self, initial: AppConfig | None) -> None:
        self.checkpoint_var = tk.StringVar(value=initial.checkpoint_path if initial else "")
        self.detector_var = tk.StringVar(value=initial.detector_path if initial else "")
        self.database_var = tk.StringVar(value=initial.database_path if initial else "")
        self.device_var = tk.StringVar(value=initial.device if initial else "cpu")
        self.config_status_var = tk.StringVar(value="未初始化")
        self.meta_var = tk.StringVar(value="尚未加载模型")

        self.single_path_var = tk.StringVar()
        self.single_status_var = tk.StringVar(value="尚未选择图片")
        self.single_summary_var = tk.StringVar(value="")

        self.verify_a_var = tk.StringVar()
        self.verify_b_var = tk.StringVar()
        self.verify_threshold_var = tk.StringVar()
        self.verify_status_var = tk.StringVar(value="尚未验证")

        self.search_path_var = tk.StringVar()
        self.search_topk_var = tk.StringVar(value="5")
        self.search_threshold_var = tk.StringVar()
        self.search_skip_var = tk.BooleanVar(value=False)
        self.search_status_var = tk.StringVar(value="尚未检索")
        self.search_best_var = tk.StringVar(value="")

        self.identity_name_var = tk.StringVar()
        self.register_image_var = tk.StringVar()
        self.store_status_var = tk.StringVar(value="尚未读取身份列表")

        self.status_var = tk.StringVar(value="就绪")

    def _build_ui(self) -> None:
        main = ttk.Frame(self.root, padding=8)
        main.pack(fill="both", expand=True)
        self.notebook = ttk.Notebook(main)
        self.notebook.pack(fill="both", expand=True)

        self.config_tab = ttk.Frame(self.notebook, padding=10)
        self.single_tab = ttk.Frame(self.notebook, padding=10)
        self.verify_tab = ttk.Frame(self.notebook, padding=10)
        self.search_tab = ttk.Frame(self.notebook, padding=10)
        self.store_tab = ttk.Frame(self.notebook, padding=10)
        self.notebook.add(self.config_tab, text="系统配置")
        self.notebook.add(self.single_tab, text="单图识别")
        self.notebook.add(self.verify_tab, text="1:1 验证")
        self.notebook.add(self.search_tab, text="1:N 检索")
        self.notebook.add(self.store_tab, text="特征库")

        self._build_config_tab()
        self._build_single_tab()
        self._build_verify_tab()
        self._build_search_tab()
        self._build_store_tab()

        ttk.Label(
            main,
            textvariable=self.status_var,
            relief="sunken",
            anchor="w",
            padding=(6, 3),
        ).pack(fill="x", pady=(6, 0))

    def _path_row(
        self,
        parent: ttk.Frame,
        row: int,
        label: str,
        variable: tk.StringVar,
        command: Callable[[], None],
    ) -> ttk.Entry:
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky="w", pady=4)
        entry = ttk.Entry(parent, textvariable=variable, width=72)
        entry.grid(row=row, column=1, sticky="we", padx=6, pady=4)
        ttk.Button(parent, text="浏览...", command=command).grid(
            row=row, column=2, pady=4
        )
        return entry

    def _register_action(self, button: ttk.Button) -> ttk.Button:
        self._action_buttons.append(button)
        return button

    # ------------------------------------------------------------------
    # config tab
    # ------------------------------------------------------------------
    def _build_config_tab(self) -> None:
        frame = ttk.LabelFrame(self.config_tab, text="模型与特征库", padding=10)
        frame.pack(fill="x")
        frame.columnconfigure(1, weight=1)

        self._path_row(frame, 0, "Checkpoint 路径", self.checkpoint_var, self._choose_checkpoint)
        self._path_row(frame, 1, "SCRFD ONNX 路径", self.detector_var, self._choose_detector)
        self._path_row(frame, 2, "SQLite 特征库路径", self.database_var, self._choose_database)

        ttk.Label(frame, text="设备").grid(row=3, column=0, sticky="w", pady=4)
        device = ttk.Combobox(
            frame,
            textvariable=self.device_var,
            values=("cpu", "cuda", "cuda:0", "cuda:1"),
            state="normal",
            width=16,
        )
        device.grid(row=3, column=1, sticky="w", padx=6, pady=4)
        ttk.Label(
            frame,
            text="本机验证范围：CPU；CUDA 不可用时会明确报错。",
            foreground="#555555",
        ).grid(row=3, column=2, sticky="w")

        self.config_button = ttk.Button(
            frame, text="初始化 / 重新加载", command=self._on_configure
        )
        self.config_button.grid(row=4, column=1, sticky="w", padx=6, pady=(10, 4))

        ttk.Label(frame, textvariable=self.config_status_var).grid(
            row=5, column=0, columnspan=3, sticky="w", pady=(8, 2)
        )
        ttk.Label(
            frame,
            textvariable=self.meta_var,
            wraplength=980,
            justify="left",
        ).grid(row=6, column=0, columnspan=3, sticky="w")

        ttk.Label(
            self.config_tab,
            text=(
                "路径仅用于本次运行；可用 `python -m app --config <json>` 预填。\n"
                "C5 不上传图片或特征，不自动扫描目录。"
            ),
            foreground="#555555",
            justify="left",
        ).pack(anchor="w", pady=(10, 0))

    # ------------------------------------------------------------------
    # single-image tab
    # ------------------------------------------------------------------
    def _build_single_tab(self) -> None:
        top = ttk.Frame(self.single_tab)
        top.pack(fill="x")
        top.columnconfigure(1, weight=1)
        self._path_row(
            top,
            0,
            "图片路径",
            self.single_path_var,
            lambda: self._choose_image(self.single_path_var, self.single_preview_label),
        )
        self.single_button = self._register_action(
            ttk.Button(top, text="检测并提取特征", command=self._on_single_analyze)
        )
        self.single_button.grid(row=1, column=1, sticky="w", padx=6, pady=6)

        previews = ttk.Frame(self.single_tab)
        previews.pack(fill="both", expand=True, pady=6)
        previews.columnconfigure(0, weight=1)
        previews.columnconfigure(1, weight=1)

        original_box = ttk.LabelFrame(previews, text="原图预览", padding=6)
        original_box.grid(row=0, column=0, sticky="nsew", padx=(0, 6))
        self.single_preview_label = ttk.Label(
            original_box, text="未选择图片", anchor="center", padding=20
        )
        self.single_preview_label.pack(fill="both", expand=True)

        aligned_box = ttk.LabelFrame(previews, text="对齐图（112×112）", padding=6)
        aligned_box.grid(row=0, column=1, sticky="nsew", padx=(6, 0))
        self.single_aligned_label = ttk.Label(
            aligned_box, text="尚未检测", anchor="center", padding=20
        )
        self.single_aligned_label.pack(fill="both", expand=True)

        ttk.Label(
            self.single_tab, textvariable=self.single_status_var, justify="left"
        ).pack(anchor="w", pady=(6, 2))
        ttk.Label(
            self.single_tab,
            textvariable=self.single_summary_var,
            justify="left",
            wraplength=980,
        ).pack(anchor="w")

    # ------------------------------------------------------------------
    # 1:1 verification tab
    # ------------------------------------------------------------------
    def _build_verify_tab(self) -> None:
        top = ttk.Frame(self.verify_tab)
        top.pack(fill="x")
        top.columnconfigure(1, weight=1)
        self._path_row(
            top,
            0,
            "图片 A",
            self.verify_a_var,
            lambda: self._choose_image(self.verify_a_var, self.verify_a_preview),
        )
        self._path_row(
            top,
            1,
            "图片 B",
            self.verify_b_var,
            lambda: self._choose_image(self.verify_b_var, self.verify_b_preview),
        )
        threshold_row = ttk.Frame(top)
        threshold_row.grid(row=2, column=1, sticky="w", padx=6, pady=4)
        ttk.Label(threshold_row, text="阈值（必填）").pack(side="left")
        ttk.Entry(threshold_row, textvariable=self.verify_threshold_var, width=12).pack(
            side="left", padx=6
        )
        ttk.Label(
            threshold_row,
            text="示例 0.42，非推荐值；必须由用户按场景设置",
            foreground="#555555",
        ).pack(side="left")

        self.verify_button = self._register_action(
            ttk.Button(top, text="执行 1:1 验证", command=self._on_verify)
        )
        self.verify_button.grid(row=3, column=1, sticky="w", padx=6, pady=6)

        previews = ttk.Frame(self.verify_tab)
        previews.pack(fill="both", expand=True, pady=6)
        previews.columnconfigure(0, weight=1)
        previews.columnconfigure(1, weight=1)
        box_a = ttk.LabelFrame(previews, text="图片 A", padding=6)
        box_a.grid(row=0, column=0, sticky="nsew", padx=(0, 6))
        self.verify_a_preview = ttk.Label(
            box_a, text="未选择图片", anchor="center", padding=20
        )
        self.verify_a_preview.pack(fill="both", expand=True)
        box_b = ttk.LabelFrame(previews, text="图片 B", padding=6)
        box_b.grid(row=0, column=1, sticky="nsew", padx=(6, 0))
        self.verify_b_preview = ttk.Label(
            box_b, text="未选择图片", anchor="center", padding=20
        )
        self.verify_b_preview.pack(fill="both", expand=True)

        ttk.Label(
            self.verify_tab,
            textvariable=self.verify_status_var,
            justify="left",
            wraplength=980,
        ).pack(anchor="w", pady=(6, 2))
        ttk.Label(
            self.verify_tab,
            text="相似度是模型输出的余弦分数，不是概率，也不等于部署认证结论。",
            foreground="#555555",
        ).pack(anchor="w")

    # ------------------------------------------------------------------
    # 1:N search tab
    # ------------------------------------------------------------------
    def _build_search_tab(self) -> None:
        top = ttk.Frame(self.search_tab)
        top.pack(fill="x")
        top.columnconfigure(1, weight=1)
        self._path_row(
            top,
            0,
            "查询图片",
            self.search_path_var,
            lambda: self._choose_image(self.search_path_var, self.search_preview),
        )
        params = ttk.Frame(top)
        params.grid(row=1, column=1, sticky="w", padx=6, pady=4)
        ttk.Label(params, text="Top-K").pack(side="left")
        ttk.Entry(params, textvariable=self.search_topk_var, width=6).pack(
            side="left", padx=(6, 16)
        )
        ttk.Label(params, text="阈值（必填）").pack(side="left")
        ttk.Entry(
            params, textvariable=self.search_threshold_var, width=12
        ).pack(side="left", padx=6)
        ttk.Label(
            params,
            text="示例 0.42，非推荐值",
            foreground="#555555",
        ).pack(side="left", padx=(0, 16))
        ttk.Checkbutton(
            params,
            text="跳过不兼容特征",
            variable=self.search_skip_var,
        ).pack(side="left")

        self.search_button = self._register_action(
            ttk.Button(top, text="执行 1:N 检索", command=self._on_search)
        )
        self.search_button.grid(row=2, column=1, sticky="w", padx=6, pady=6)

        body = ttk.Frame(self.search_tab)
        body.pack(fill="both", expand=True, pady=6)
        body.columnconfigure(0, weight=1)

        preview_box = ttk.LabelFrame(body, text="查询图片预览", padding=6)
        preview_box.grid(row=0, column=0, sticky="ew", pady=(0, 6))
        self.search_preview = ttk.Label(
            preview_box, text="未选择图片", anchor="center", padding=10
        )
        self.search_preview.pack(fill="both", expand=True)

        ttk.Label(
            body, textvariable=self.search_status_var, justify="left"
        ).grid(row=1, column=0, sticky="w", pady=(2, 2))
        ttk.Label(
            body, textvariable=self.search_best_var, justify="left"
        ).grid(row=2, column=0, sticky="w", pady=(0, 4))

        tree_frame = ttk.Frame(body)
        tree_frame.grid(row=3, column=0, sticky="nsew")
        body.rowconfigure(3, weight=1)
        tree_frame.columnconfigure(0, weight=1)
        columns = ("rank", "identity_id", "name", "score", "samples")
        self.search_tree = ttk.Treeview(
            tree_frame, columns=columns, show="headings", height=8
        )
        headings = {
            "rank": ("排名", 60),
            "identity_id": ("身份 ID", 260),
            "name": ("姓名", 180),
            "score": ("相似度", 120),
            "samples": ("样本数", 90),
        }
        for column, (text, width) in headings.items():
            self.search_tree.heading(column, text=text)
            self.search_tree.column(column, width=width, anchor="center")
        self.search_tree.grid(row=0, column=0, sticky="nsew")
        scroll = ttk.Scrollbar(
            tree_frame, orient="vertical", command=self.search_tree.yview
        )
        scroll.grid(row=0, column=1, sticky="ns")
        self.search_tree.configure(yscrollcommand=scroll.set)

        ttk.Label(body, text="跳过原因").grid(row=4, column=0, sticky="w", pady=(6, 2))
        self.skip_reasons_text = tk.Text(body, height=3, wrap="word", state="disabled")
        self.skip_reasons_text.grid(row=5, column=0, sticky="ew")

    # ------------------------------------------------------------------
    # feature store tab
    # ------------------------------------------------------------------
    def _build_store_tab(self) -> None:
        toolbar = ttk.Frame(self.store_tab)
        toolbar.pack(fill="x")
        self.refresh_button = self._register_action(
            ttk.Button(toolbar, text="刷新身份列表", command=self._refresh_identities)
        )
        self.refresh_button.pack(side="left")

        tree_frame = ttk.Frame(self.store_tab)
        tree_frame.pack(fill="both", expand=True, pady=6)
        tree_frame.columnconfigure(0, weight=1)
        tree_frame.rowconfigure(0, weight=1)
        columns = ("identity_id", "name", "samples")
        self.identity_tree = ttk.Treeview(
            tree_frame, columns=columns, show="headings", height=10
        )
        for column, text, width in (
            ("identity_id", "身份 ID", 320),
            ("name", "姓名", 220),
            ("samples", "样本数", 100),
        ):
            self.identity_tree.heading(column, text=text)
            self.identity_tree.column(column, width=width, anchor="center")
        self.identity_tree.grid(row=0, column=0, sticky="nsew")
        scroll = ttk.Scrollbar(
            tree_frame, orient="vertical", command=self.identity_tree.yview
        )
        scroll.grid(row=0, column=1, sticky="ns")
        self.identity_tree.configure(yscrollcommand=scroll.set)

        create_box = ttk.LabelFrame(self.store_tab, text="新建身份", padding=8)
        create_box.pack(fill="x", pady=(0, 6))
        create_box.columnconfigure(1, weight=1)
        ttk.Label(create_box, text="身份名称").grid(row=0, column=0, sticky="w")
        ttk.Entry(create_box, textvariable=self.identity_name_var, width=40).grid(
            row=0, column=1, sticky="we", padx=6
        )
        self.create_button = self._register_action(
            ttk.Button(create_box, text="创建身份", command=self._on_create_identity)
        )
        self.create_button.grid(row=0, column=2, padx=6)

        register_box = ttk.LabelFrame(self.store_tab, text="注册人脸样本", padding=8)
        register_box.pack(fill="x", pady=(0, 6))
        register_box.columnconfigure(1, weight=1)
        ttk.Label(register_box, text="图片路径").grid(row=0, column=0, sticky="w")
        ttk.Entry(register_box, textvariable=self.register_image_var, width=60).grid(
            row=0, column=1, sticky="we", padx=6
        )
        ttk.Button(
            register_box,
            text="浏览...",
            command=lambda: self._choose_image(
                self.register_image_var, None, preview=False
            ),
        ).grid(row=0, column=2, padx=(0, 6))
        self.register_button = self._register_action(
            ttk.Button(register_box, text="登记到选中身份", command=self._on_register_face)
        )
        self.register_button.grid(row=1, column=1, sticky="w", padx=6, pady=(6, 0))

        ttk.Label(
            self.store_tab, textvariable=self.store_status_var, justify="left"
        ).pack(anchor="w", pady=(4, 2))
        ttk.Label(
            self.store_tab,
            text=(
                "注册会写入 SQLite 特征库；C5 不提供删除/数据库编辑入口。\n"
                "特征库属于敏感生物识别数据，请限制访问权限。"
            ),
            foreground="#555555",
            justify="left",
        ).pack(anchor="w")

    # ------------------------------------------------------------------
    # file dialogs / preview
    # ------------------------------------------------------------------
    def _choose_checkpoint(self) -> None:
        path = filedialog.askopenfilename(
            parent=self.root,
            title="选择 ArcFace Checkpoint",
            filetypes=[("PyTorch Checkpoint", "*.pt *.pth *.ckpt"), ("所有文件", "*.*")],
        )
        if path:
            self.checkpoint_var.set(path)

    def _choose_detector(self) -> None:
        path = filedialog.askopenfilename(
            parent=self.root,
            title="选择 SCRFD KPS ONNX 模型",
            filetypes=[("ONNX 模型", "*.onnx"), ("所有文件", "*.*")],
        )
        if path:
            self.detector_var.set(path)

    def _choose_database(self) -> None:
        path = filedialog.asksaveasfilename(
            parent=self.root,
            title="选择或新建 SQLite 特征库",
            defaultextension=".db",
            filetypes=[("SQLite", "*.db *.sqlite *.sqlite3"), ("所有文件", "*.*")],
        )
        if path:
            self.database_var.set(path)

    def _choose_image(
        self,
        variable: tk.StringVar,
        preview_label: ttk.Label | None,
        *,
        preview: bool = True,
    ) -> None:
        path = filedialog.askopenfilename(
            parent=self.root,
            title="选择图片",
            filetypes=[
                ("图片文件", "*.jpg *.jpeg *.png *.bmp *.webp"),
                ("所有文件", "*.*"),
            ],
        )
        if not path:
            return
        variable.set(path)
        if preview and preview_label is not None:
            self._show_preview(path, preview_label)

    def _show_preview(self, path: str, label: ttk.Label) -> None:
        try:
            with Image.open(path) as image:
                thumbnail = image.convert("RGB")
                thumbnail.thumbnail((360, 360), Image.Resampling.LANCZOS)
                photo = ImageTk.PhotoImage(thumbnail)
        except (OSError, UnidentifiedImageError) as exc:
            self._handle_error(exc)
            self._clear_label(label, "预览失败")
            return
        label.configure(image=photo, text="")
        self._preview_images[str(label)] = photo

    def _show_image(self, image: Image.Image, label: ttk.Label) -> None:
        thumbnail = image.convert("RGB")
        thumbnail.thumbnail((360, 360), Image.Resampling.LANCZOS)
        photo = ImageTk.PhotoImage(thumbnail)
        label.configure(image=photo, text="")
        self._preview_images[str(label)] = photo

    @staticmethod
    def _clear_label(label: ttk.Label, text: str) -> None:
        label.configure(image="", text=text)

    # ------------------------------------------------------------------
    # persistent worker / result polling
    # ------------------------------------------------------------------
    def _run_async(
        self,
        description: str,
        work: Callable[[], Any],
        on_success: Callable[[Any], None],
    ) -> None:
        if self._busy or self._closing or self._closed:
            return
        task_id = self._worker.submit(description, work)
        if task_id is None:
            self.status_var.set("后台工作线程不可用")
            return
        self._pending[task_id] = on_success
        self._busy = True
        self._refresh_action_buttons()
        self.status_var.set(f"{description}...")

    def _poll_queue(self) -> None:
        if self._closed:
            return
        try:
            for event in self._worker.poll():
                self._handle_worker_event(event)
                if self._closed:
                    return
        except Exception:  # noqa: BLE001 - keep the UI alive
            self.logger.exception("failed to poll background worker")
        if not self._closed:
            try:
                if self.root.winfo_exists():
                    self._poll_after_id = self.root.after(100, self._poll_queue)
            except tk.TclError:
                pass

    def _handle_worker_event(self, event: WorkerEvent) -> None:
        if event.kind == "closed":
            self._worker_finished = True
            self._pending.clear()
            if event.error is not None:
                self.logger.error("controller close failed: %s", event.error)
            self._finalize_close()
            return
        if self._closing or self._closed:
            # Do not show late business dialogs during shutdown.
            self._pending.pop(event.task_id, None)
            return

        callback = self._pending.pop(event.task_id, None)
        self._busy = False
        self._refresh_action_buttons()
        self.status_var.set("就绪")
        if event.kind == "error":
            self._handle_error(event.error)
        elif callback is not None:
            try:
                callback(event.result)
            except Exception as exc:  # noqa: BLE001 - UI formatting
                self.logger.exception("GUI result handling failed")
                self._handle_error(exc)

    def _handle_error(self, exc: BaseException) -> None:
        if self._closing or self._closed:
            return
        message = friendly_error(exc)
        self.status_var.set(message)
        messagebox.showerror("操作失败", message, parent=self.root)

    def _refresh_action_buttons(self) -> None:
        state = (
            "normal"
            if self._configured
            and not self._busy
            and not self._closing
            and not self._closed
            else "disabled"
        )
        for button in self._action_buttons:
            button.configure(state=state)
        self.config_button.configure(
            state="disabled" if self._busy or self._closing or self._closed else "normal"
        )

    def _begin_close(self) -> None:
        if self._closing or self._closed:
            return
        self._closing = True
        self._refresh_action_buttons()
        self.status_var.set("正在安全关闭...")
        if not self._worker.request_close(self.controller.close):
            self._finalize_close()

    def _finalize_close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._closing = False
        if self._poll_after_id is not None:
            try:
                self.root.after_cancel(self._poll_after_id)
            except tk.TclError:
                pass
            self._poll_after_id = None
        try:
            self._worker.join(timeout=2.0)
        except Exception:  # noqa: BLE001 - best-effort shutdown
            self.logger.exception("failed to join background worker")
        try:
            self.root.destroy()
        except tk.TclError:
            pass

    def shutdown(self, timeout: float = 3.0) -> None:
        """Safely close the worker and controller; safe to call twice."""

        if self._closed:
            return
        self._begin_close()
        try:
            self._worker.join(timeout=timeout)
        except Exception:  # noqa: BLE001 - best-effort shutdown
            self.logger.exception("failed to join background worker")
        self._finalize_close()

    # ------------------------------------------------------------------
    # actions
    # ------------------------------------------------------------------
    def _on_configure(self) -> None:
        try:
            config = AppConfig(
                checkpoint_path=self.checkpoint_var.get().strip(),
                detector_path=self.detector_var.get().strip(),
                database_path=self.database_var.get().strip(),
                device=self.device_var.get().strip() or "cpu",
            )
            config.validate()
        except ConfigError as exc:
            self._handle_error(exc)
            return
        self.config_status_var.set("正在加载...")
        self._run_async(
            "正在加载模型与特征库",
            lambda: self.controller.configure(config),
            self._on_configured,
        )

    def _on_configured(self, status: SystemStatus) -> None:
        self._configured = True
        self._refresh_action_buttons()
        self.config_status_var.set("初始化成功")
        self.meta_var.set(
            "Checkpoint: "
            f"format={status.checkpoint_format_version}, "
            f"epoch={status.checkpoint_epoch}, step={status.checkpoint_global_step}, "
            f"sha={status.checkpoint_sha256[:12]}, dim={status.embedding_dim}, "
            f"extractor={status.extractor_version}, device={status.device}"
        )

    def _on_single_analyze(self) -> None:
        path = self.single_path_var.get().strip()
        if not path:
            messagebox.showinfo("提示", "请先选择图片。", parent=self.root)
            return
        self.single_status_var.set("正在检测...")
        self._run_async(
            "正在检测并提取特征",
            lambda: self.controller.analyze_image(path),
            self._on_single_result,
        )

    def _on_single_result(self, result: ImageAnalysis) -> None:
        self._show_image(result.aligned_image, self.single_aligned_label)
        self.single_status_var.set(
            f"检测成功：det_score={result.det_score:.4f}, "
            f"bbox=({result.bbox[0]:.1f}, {result.bbox[1]:.1f}, "
            f"{result.bbox[2]:.1f}, {result.bbox[3]:.1f})"
        )
        self.single_summary_var.set(
            f"embedding_dim={result.embedding_dim}, "
            f"norm={result.embedding_norm:.6f}, "
            f"checkpoint={result.checkpoint_sha256_prefix}, "
            f"format={result.checkpoint_format_version}, "
            f"extractor={result.extractor_version}"
        )

    def _on_verify(self) -> None:
        image_a = self.verify_a_var.get().strip()
        image_b = self.verify_b_var.get().strip()
        if not image_a or not image_b:
            messagebox.showinfo("提示", "请选择两张图片。", parent=self.root)
            return
        try:
            threshold = float(self.verify_threshold_var.get().strip())
        except ValueError:
            messagebox.showerror(
                "阈值无效", "请输入 [-1,1] 内的数值阈值。", parent=self.root
            )
            return
        self.verify_status_var.set("正在验证...")
        self._run_async(
            "正在执行 1:1 验证",
            lambda: self.controller.verify(image_a, image_b, threshold=threshold),
            self._on_verify_result,
        )

    def _on_verify_result(self, result: Any) -> None:
        match = "匹配" if result.is_match else "不匹配"
        self.verify_status_var.set(
            f"结果：{match}\n"
            f"similarity={result.similarity:.6f}, threshold={result.threshold:.6f}\n"
            f"checkpoint={result.checkpoint_sha256[:12]}, "
            f"format={result.checkpoint_format_version}, "
            f"extractor={result.extractor_version}"
        )

    def _on_search(self) -> None:
        path = self.search_path_var.get().strip()
        if not path:
            messagebox.showinfo("提示", "请选择查询图片。", parent=self.root)
            return
        try:
            top_k = int(self.search_topk_var.get().strip())
            threshold = float(self.search_threshold_var.get().strip())
        except ValueError:
            messagebox.showerror(
                "参数无效", "Top-K 必须是整数，阈值必须是数值。", parent=self.root
            )
            return
        self.search_status_var.set("正在检索...")
        self._run_async(
            "正在执行 1:N 检索",
            lambda: self.controller.search(
                path,
                top_k=top_k,
                threshold=threshold,
                skip_incompatible=self.search_skip_var.get(),
            ),
            self._on_search_result,
        )

    def _on_search_result(self, result: Any) -> None:
        self.search_status_var.set(
            f"status={result.status}; total={result.total_features}, "
            f"compatible={result.compatible_features}, "
            f"skipped={result.skipped_incompatible}"
        )
        if result.best_match is None:
            self.search_best_var.set("best_match=无（低于阈值或没有兼容特征）")
        else:
            self.search_best_var.set(
                f"best_match={result.best_match.identity_name} "
                f"({result.best_match.identity_id}), "
                f"score={result.best_match.score:.6f}"
            )
        for item in self.search_tree.get_children():
            self.search_tree.delete(item)
        for rank, match in enumerate(result.matches, start=1):
            self.search_tree.insert(
                "",
                "end",
                values=(
                    rank,
                    match.identity_id,
                    match.identity_name,
                    f"{match.score:.6f}",
                    match.sample_count,
                ),
            )
        reasons = "\n".join(result.skip_reasons) if result.skip_reasons else "无"
        self.skip_reasons_text.configure(state="normal")
        self.skip_reasons_text.delete("1.0", "end")
        self.skip_reasons_text.insert("1.0", reasons)
        self.skip_reasons_text.configure(state="disabled")

    def _refresh_identities(self) -> None:
        self.store_status_var.set("正在读取身份列表...")
        self._run_async(
            "正在读取身份列表",
            self.controller.list_identities,
            self._on_identities,
        )

    def _on_identities(self, identities: list[IdentitySummary]) -> None:
        for item in self.identity_tree.get_children():
            self.identity_tree.delete(item)
        for identity in identities:
            self.identity_tree.insert(
                "",
                "end",
                values=(identity.identity_id, identity.name, identity.sample_count),
            )
        self.store_status_var.set(f"共 {len(identities)} 个身份。")

    def _on_create_identity(self) -> None:
        name = self.identity_name_var.get().strip()
        if not name:
            messagebox.showinfo("提示", "请输入身份名称。", parent=self.root)
            return
        self.store_status_var.set("正在创建身份...")
        self._run_async(
            "正在创建身份",
            lambda: self.controller.create_identity(name),
            self._on_identity_created,
        )

    def _on_identity_created(self, identity_id: str) -> None:
        self.store_status_var.set(f"已创建身份：{identity_id}")
        self.identity_name_var.set("")
        self._refresh_identities()

    def _on_register_face(self) -> None:
        selection = self.identity_tree.selection()
        if not selection:
            messagebox.showinfo("提示", "请先在身份列表中选择一个身份。", parent=self.root)
            return
        identity_id = str(self.identity_tree.item(selection[0], "values")[0])
        image_path = self.register_image_var.get().strip()
        if not image_path:
            messagebox.showinfo("提示", "请选择要注册的图片。", parent=self.root)
            return
        self.store_status_var.set("正在提取并登记特征...")
        self._run_async(
            "正在注册人脸样本",
            lambda: self.controller.register_face(identity_id, image_path),
            self._on_registered,
        )

    def _on_registered(self, result: RegistrationResult) -> None:
        self.store_status_var.set(
            f"已登记样本：feature_id={result.feature_id}, "
            f"det_score={result.det_score:.4f}, "
            f"dim={result.embedding_dim}, norm={result.embedding_norm:.6f}"
        )
        self.register_image_var.set("")
        self._refresh_identities()

    def _on_close(self) -> None:
        if self._closing or self._closed:
            return
        if self._busy:
            if not messagebox.askyesno(
                "确认退出",
                "仍有操作正在进行，是否等待任务完成后安全关闭？",
                parent=self.root,
            ):
                return
        self._begin_close()


def main(config_path: str | None = None) -> int:
    root = tk.Tk()
    initial_config = None
    if config_path:
        try:
            initial_config = load_config(config_path)
        except ConfigError as exc:
            messagebox.showerror("配置错误", friendly_error(exc), parent=root)
    app = FaceRecognitionApp(root, initial_config=initial_config)
    try:
        root.mainloop()
    finally:
        app.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
