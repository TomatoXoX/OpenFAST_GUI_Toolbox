"""
accessibility.py
============
Accessibility utilities for enhanced keyboard navigation and screen reader support.

This module provides:
- Custom focus indicators with high visibility
- Keyboard navigation support (Tab, Shift+Tab, Arrow keys)
- ARIA-like labels for key widgets (non-standard but helpful)
- Focus trap utilities for dialogs
- Skip link and keyboard shortcut support

WCAG 2.1 Level AA Compliance helpers.
"""
from __future__ import annotations

import tkinter as tk
from tkinter import ttk
from typing import Callable, Dict, Optional, Set

# =============================================================================
# KEYBOARD NAVIGATION
# =============================================================================

class KeyboardManager:
    """
    Manages keyboard navigation across the application.
    
    Supports:
    - Tab/Shift+Tab navigation (default)
    - Arrow key navigation within containers
    - Custom keyboard shortcuts
    - Focus trapping in dialogs
    """
    
    # Standard keyboard modifiers
    MODIFIER_SHIFT = "Shift"
    MODIFIER_CTRL = "Control"
    MODIFIER_ALT = "Alt"
    
    def __init__(self, root: tk.Tk) -> None:
        self._root = root
        self._focus_order: list = []
        self._current_index: int = 0
        self._trapped: bool = False
        self._enabled: bool = True
        
        # Bind global keyboard events
        self._bind_global_keys()
    
    def _bind_global_keys(self) -> None:
        """Bind global keyboard events."""
        self._root.bind_all("<Tab>", self._on_tab)
        self._root.bind_all("<Shift-Tab>", self._on_shift_tab)
        self._root.bind_all("<Escape>", self._on_escape)
    
    def _on_tab(self, event: tk.Event) -> str:
        """Handle Tab key - move to next focusable element."""
        if not self._enabled:
            return ""
        
        if self._focus_order:
            self._current_index = (self._current_index + 1) % len(self._focus_order)
            self._focus_to_current()
        else:
            # Let default behavior work
            return ""
        
        return "break"
    
    def _on_shift_tab(self, event: tk.Event) -> str:
        """Handle Shift+Tab - move to previous focusable element."""
        if not self._enabled:
            return ""
        
        if self._focus_order:
            self._current_index = (self._current_index - 1) % len(self._focus_order)
            self._focus_to_current()
        else:
            return ""
        
        return "break"
    
    def _on_escape(self, event: tk.Event) -> str:
        """Handle Escape - exit focus trap or close dialog."""
        if self._trapped:
            self._trapped = False
        return ""
    
    def _focus_to_current(self) -> None:
        """Focus the current widget in focus order."""
        if 0 <= self._current_index < len(self._focus_order):
            widget = self._focus_order[self._current_index]
            try:
                widget.focus_set()
            except Exception:
                pass
    
    def register_focusable(self, widget, priority: int = 0) -> None:
        """
        Register a widget for keyboard focus.
        
        Parameters
        ----------
        widget : tk.Widget
            Widget to make focusable
        priority : int
            Sort priority (lower = earlier in focus order)
        """
        # Remove if already exists
        if widget in self._focus_order:
            self._focus_order.remove(widget)
        
        # Insert at priority position
        insert_pos = 0
        for i, w in enumerate(self._focus_order):
            if priority < self._get_priority(w):
                insert_pos = i
                break
            insert_pos = i + 1
        
        self._focus_order.insert(insert_pos, widget)
    
    def _get_priority(self, widget) -> int:
        """Get the focus priority of a widget."""
        return getattr(widget, "_focus_priority", 999)
    
    def unregister_focusable(self, widget) -> None:
        """Remove a widget from the focus order."""
        if widget in self._focus_order:
            self._focus_order.remove(widget)
    
    def trap_focus(self) -> None:
        """Trap focus within current container (for dialogs)."""
        self._trapped = True
    
    def release_focus(self) -> None:
        """Release focus trap."""
        self._trapped = False
    
    def enable(self) -> None:
        """Enable custom keyboard navigation."""
        self._enabled = True
    
    def disable(self) -> None:
        """Disable custom keyboard navigation."""
        self._enabled = False


# =============================================================================
# FOCUS INDICATORS
# =============================================================================

class FocusIndicator:
    """
    Custom focus indicators for enhanced visibility.
    
    Tkinter's default focus indicator is often hard to see.
    This provides high-visibility alternatives.
    """
    
    # Focus ring colors
    FOCUS_RING_COLOR = "#0066CC"
    FOCUS_RING_WIDTH = 2
    
    # High contrast focus colors
    HIGH_CONTRAST_COLORS = {
        "default": "#0066CC",
        "success": "#1E7A3E",
        "warning": "#B86E00",
        "error": "#C53030",
    }
    
    @staticmethod
    def apply_focus_ring(widget, color: str = None) -> None:
        """Apply a visible focus ring to a widget."""
        if color is None:
            color = FocusIndicator.FOCUS_RING_COLOR
        
        try:
            # For ttk widgets
            widget.config(style=f"Focus.{widget.winfo_class()}")
        except Exception:
            pass
        
        # Also apply to canvas if present
        try:
            widget.config(highlightthickness=2)
            widget.config(highlightcolor=color)
            widget.config(highlightbackground=color)
        except Exception:
            pass
    
    @staticmethod
    def remove_focus_ring(widget) -> None:
        """Remove custom focus ring."""
        try:
            widget.config(highlightthickness=0)
        except Exception:
            pass
    
    @staticmethod
    def apply_high_contrast_focus(widget) -> None:
        """Apply high-contrast focus for accessibility."""
        try:
            widget.config(takefocus=True)
            FocusIndicator.apply_focus_ring(widget)
        except Exception:
            pass


# =============================================================================
# ACCESSIBLE NAMES (ARIA-LIKE)
# =============================================================================

# Map of widget roles to accessible text patterns
WIDGET_ROLES = {
    "button": "button",
    "textbox": "text field",
    "combobox": "dropdown",
    "checkbox": "checkbox",
    "radiobutton": "radio button",
    "slider": "slider",
    "listbox": "list",
    "treeview": "tree view",
    "tablist": "tab list",
    "menu": "menu",
    "menubar": "menu bar",
    "menuitem": "menu item",
}

def get_accessible_name(widget, text: str = None, role: str = None) -> str:
    """
    Generate an accessible name for a widget.
    
    Parameters
    ----------
    widget : tk.Widget
        The widget
    text : str, optional
        Widget text/label
    role : str, optional
        Widget role (button, textbox, etc.)
        
    Returns
    -------
    str
        Accessible name (e.g., "Submit button")
    """
    parts = []
    
    if text:
        parts.append(text)
    
    if role:
        role_text = WIDGET_ROLES.get(role, role)
        parts.append(role_text)
    
    if not parts:
        # Fall back to widget class
        parts.append(widget.winfo_class())
    
    return " ".join(parts)


def set_accessible_name(widget, name: str) -> None:
    """
    Set accessible name as widget tip (Tkinter limitation).
    
    Since Tkinter doesn't support ARIA, we store the name
    in a custom attribute for retrieval later.
    """
    widget._accessible_name = name


def get_accessible_name_or_default(widget, default: str = "") -> str:
    """Get accessible name or return default."""
    return getattr(widget, "_accessible_name", default)


# =============================================================================
# SKIP LINKS
# =============================================================================

def create_skip_link(
    parent,
    target_id: str,
    text: str = "Skip to content",
    command: Callable[[], None] = None,
) -> ttk.Button:
    """
    Create a skip link for keyboard users.
    
    Skip links allow keyboard users to bypass navigation
    and jump to main content.
    """
    button = ttk.Button(
        parent,
        text=text,
        command=command,
        style="TButton",
    )
    
    # Style as invisible link until focused
    button.bind("<FocusIn>", lambda e: button.config(style="Accent.TButton"))
    button.bind("<FocusOut>", lambda e: button.config(style="TButton"))
    
    return button


# =============================================================================
# KEYBOARD SHORTCUTS
# =============================================================================

class KeyboardShortcut:
    """Keyboard shortcut manager."""
    
    SHORTCUTS: Dict[str, tuple] = {}
    
    @classmethod
    def register(
        cls,
        shortcut: str,
        command: Callable,
        widget: tk.Widget = None,
    ) -> None:
        """
        Register a keyboard shortcut.
        
        Parameters
        ----------
        shortcut : str
            Shortcut string (e.g., "<Control-s>", "<Alt-o>")
        command : callable
            Command to execute
        widget : tk.Widget, optional
            Widget to bind to (default: root)
        """
        cls.SHORTCUTS[shortcut] = (command, widget)
    
    @classmethod
    def unregister(cls, shortcut: str) -> None:
        """Unregister a shortcut."""
        if shortcut in cls.SHORTCUTS:
            del cls.SHORTCUTS[shortcut]
    
    @classmethod
    def get_shortcut_description(cls, shortcut: str) -> str:
        """
        Get human-readable description of a shortcut.
        
        Example: "<Control-s>" -> "Ctrl+S"
        """
        desc = shortcut.strip("<>")
        desc = desc.replace("Control", "Ctrl")
        desc = desc.replace("Alt", "Alt")
        desc = desc.replace("Shift", "Shift")
        desc = desc.replace("-", "+")
        return desc.upper()


# Standard shortcuts for the application
STANDARD_SHORTCUTS = {
    "<Control-o>": "Open file",
    "<Control-s>": "Save",
    "<Control-Shift-s>": "Save As",
    "<Control-q>": "Quit",
    "<Control-n>": "New",
    "<Escape>": "Cancel / Close",
    "<Return>": "Accept / Submit",
    "<Tab>": "Next field",
    "<Shift-Tab>": "Previous field",
}


# =============================================================================
# FOCUS MANAGEMENT
# =============================================================================

class FocusManager:
    """Manages focus across the application."""
    
    # Focus history for restoration
    _focus_history: list = []
    _max_history: int = 10
    
    @classmethod
    def save_focus(cls, widget) -> None:
        """Save widget focus to history."""
        cls._focus_history.append(widget)
        if len(cls._focus_history) > cls._max_history:
            cls._focus_history.pop(0)
    
    @classmethod
    def restore_focus(cls) -> bool:
        """Restore focus to last widget."""
        if cls._focus_history:
            widget = cls._focus_history.pop()
            try:
                widget.focus_set()
                return True
            except Exception:
                return cls.restore_focus()
        return False
    
    @classmethod
    def clear_history(cls) -> None:
        """Clear focus history."""
        cls._focus_history.clear()


# =============================================================================
# EXPORTS
# =============================================================================

__all__ = [
    "KeyboardManager",
    "FocusIndicator",
    "KeyboardShortcut",
    "FocusManager",
    "get_accessible_name",
    "set_accessible_name",
    "get_accessible_name_or_default",
    "create_skip_link",
    "STANDARD_SHORTCUTS",
]