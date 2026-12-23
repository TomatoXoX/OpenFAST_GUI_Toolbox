"""
views/main_window.py
================
Root Tkinter window and the central message-dispatch loop.

Responsibilities
-------------
* Create the root ``tk.Tk`` window with correct DPI settings.
* Build the ``ttk.Notebook`` and instantiate one tab class per tab.
* Run ``root.after(100, process_queue)`` to poll the ViewModel's message
  queue on the main thread and route messages to the correct tab.

This is the only place in the View layer that knows about all tabs.

Design System
-----------
This module uses the design_system module for:
- Professional color palette (WCAG AA compliant)
- Refined typography (Segoe UI, Consolas)
- Consistent spacing (4px grid system)
- Custom ttk theme configuration
"""
from __future__ import annotations

import queue
import tkinter as tk
from pathlib import Path
from tkinter import messagebox, ttk
from typing import Any, Dict

from design_system import Colors, Spacing, Theme, Accessibility
from viewmodels.app_viewmodel import AppViewModel
from views.setup_tab import SetupTab
from views.run_tab import RunTab
from views.post_proc_tab import PostProcTab
from views.tutorial_tab import TutorialTab


class MainWindow:
    """
    Creates the application window, builds all tabs, and owns the message loop.

    Parameters
    ----------
    root:
        A ``tk.Tk`` instance (caller is responsible for ``mainloop()``).
    vm:
        The :class:`AppViewModel` instance shared by all tabs.
    """

    _POLL_INTERVAL_MS = 100
    LOG_MAX_LINES = 6_000
    LOG_PURGE_CHUNK = 800
    
    # Tab names for reference
    TUTORIAL_TAB_NAME = "Tutorial"
    SETUP_TAB_NAME = "1. Setup Cases"
    RUN_TAB_NAME = "2. Run Simulations"
    POST_PROC_TAB_NAME = "3. Post-Process Results"

    def __init__(self, root: tk.Tk, vm: AppViewModel) -> None:
        self._root = root
        self._vm = vm

        self._configure_window()
        self._configure_style()
        self._build_notebook()
        self._start_message_loop()
        
        # Apply accessibility enhancements
        self._setup_accessibility()

    # ------------------------------------------------------------------
    # Window setup
    # ------------------------------------------------------------------

    def _configure_window(self) -> None:
        """Configure window properties with design system colors."""
        self._root.title("OpenFAST Test Case Workflow Manager")
        self._root.geometry("1200x850")
        
        # Apply design system background
        self._root.configure(bg=Colors.BG_PRIMARY)
        
        # Set minimum size for responsiveness
        self._root.minsize(900, 600)
        
        self._set_icon()

    def _set_icon(self) -> None:
        try:
            icon = Path(__file__).parent.parent / "logo.ico"
            if icon.exists():
                self._root.iconbitmap(str(icon))
        except Exception:
            pass

    def _configure_style(self) -> None:
        """Configure styles using design system theme."""
        # Use the design system theme configuration
        Theme.configure(self._root)
        
        # Additional custom styles (only if design system doesn't cover them)
        style = ttk.Style()
        try:
            style.theme_use("clam")
        except Exception:
            pass
        
        # Ensure accent button style exists (ttk.Style doesn't have style_names())
        try:
            style.configure("Accent.TButton")
        except Exception:
            style.configure("Accent.TButton", foreground="white", background="#0078D7")
            style.map("Accent.TButton", background=[("active", "#005A9E")])

    # ------------------------------------------------------------------
    # Notebook / tabs
    # ------------------------------------------------------------------

    def _build_notebook(self) -> None:
        """Build the tabbed interface with design system styling."""
        # Configure notebook with design system colors
        nb = ttk.Notebook(self._root)
        nb.configure(style="TNotebook")
        
        # Pack with consistent spacing
        nb.pack(fill="both", expand=True, padx=Spacing.MD, pady=Spacing.MD)

        # Instantiate tabs
        self._tutorial_tab = TutorialTab(nb)
        self._setup_tab   = SetupTab(nb, self._vm)
        self._run_tab     = RunTab(nb, self._vm)
        self._post_tab    = PostProcTab(nb, self._vm)

        # Add tabs with clear labels
        nb.add(self._tutorial_tab, text=self.TUTORIAL_TAB_NAME)
        nb.add(self._setup_tab,    text=self.SETUP_TAB_NAME)
        nb.add(self._run_tab,      text=self.RUN_TAB_NAME)
        nb.add(self._post_tab,     text=self.POST_PROC_TAB_NAME)

        self._notebook = nb

        # Map notebook frame -> tab object for fast routing
        self._tab_map = {
            str(self._setup_tab): self._setup_tab,
            str(self._run_tab):   self._run_tab,
            str(self._post_tab):  self._post_tab,
        }
        
        # Bind tab change event for keyboard navigation
        nb.bind("<<NotebookTabChanged>>", self._on_tab_changed)

    # ------------------------------------------------------------------
    # Message-queue polling loop
    # ------------------------------------------------------------------

    def _start_message_loop(self) -> None:
        self._root.after(self._POLL_INTERVAL_MS, self._process_queue)

    def _process_queue(self) -> None:
        try:
            while True:
                channel, payload = self._vm.message_queue.get_nowait()
                self._dispatch(channel, payload)
        except queue.Empty:
            pass
        finally:
            self._root.after(self._POLL_INTERVAL_MS, self._process_queue)

    def _dispatch(self, channel: str, payload: Any) -> None:
        """Route a channel+payload to the correct tab or handle it here."""

        # --- Setup tab channels ---
        if channel in ("setup_log", "discovery_complete", "config_loaded"):
            self._setup_tab.handle_message(channel, payload)

        # --- Run tab channels ---
        elif channel.startswith("run_") or channel == "enable_run_button":
            self._run_tab.handle_message(channel, payload)

        # --- Post-proc tab channels ---
        elif channel.startswith("post_proc_") or channel == "enable_post_proc_button":
            self._post_tab.handle_message(channel, payload)

        # --- Cross-tab notifications ---
        elif channel == "cases_generated":
            cases: list = payload
            self._setup_tab.handle_message(channel, payload)
            if cases and messagebox.askyesno(
                "Success",
                f"Generated {len(cases)} test cases.\nSwitch to 'Run Simulations' tab?",
            ):
                self._notebook.select(self._run_tab)
                self._run_tab._load_cases()

        # --- Dialog requests (emitted by ViewModel when a dialog is needed) ---
        elif channel == "dialog_browse_test_dir":
            import tkinter.filedialog as fd
            d = fd.askdirectory(title="Select Test Case Directory")
            if d:
                self._vm.output_dir = d

        # --- Errors / warnings ---
        elif channel == "error":
            messagebox.showerror("Error", str(payload))
        elif channel == "warn":
            messagebox.showwarning("Warning", str(payload))

    # ------------------------------------------------------------------
    # Accessibility & Keyboard Navigation
    # ------------------------------------------------------------------
    
    def _setup_accessibility(self) -> None:
        """Setup accessibility features."""
        # Bind keyboard shortcuts
        self._root.bind_all("<Control-Tab>", self._on_next_tab)
        self._root.bind_all("<Control-Prior>", self._on_next_tab)  # Page Up
        self._root.bind_all("<Control-Shift-Tab>", self._on_prev_tab)
        self._root.bind_all("<Control-Next>", self._on_prev_tab)  # Page Down
        self._root.bind_all("<Alt-1>", lambda e: self._notebook.select(0))
        self._root.bind_all("<Alt-2>", lambda e: self._notebook.select(1))
        self._root.bind_all("<Alt-3>", lambda e: self._notebook.select(2))
        self._root.bind_all("<Alt-4>", lambda e: self._notebook.select(3))
    
    def _on_tab_changed(self, event=None) -> None:
        """Handle tab change event."""
        pass
    
    def _on_next_tab(self, event=None) -> None:
        """Switch to next tab with Ctrl+Tab."""
        current = self._notebook.index("current")
        next_tab = (current + 1) % self._notebook.index("end")
        self._notebook.select(next_tab)
        return "break"
    
    def _on_prev_tab(self, event=None) -> None:
        """Switch to previous tab with Ctrl+Shift+Tab."""
        current = self._notebook.index("current")
        prev_tab = (current - 1) % self._notebook.index("end")
        self._notebook.select(prev_tab)
        return "break"
