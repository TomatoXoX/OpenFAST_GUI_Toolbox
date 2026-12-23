"""
design_system.py
==============
Design system constants and theming for the OpenFAST Workflow Manager.

This module defines the visual design language including:
- Color palette (professional, accessible)
- Typography (refined, legible)
- Spacing and layout constants
- Custom ttk theme configuration
- Accessibility utilities

The design aesthetic: Modern professional with refined minimalism.
Clean lines, generous whitespace, subtle depth, and purposeful color.
"""
from __future__ import annotations

import tkinter as tk
from tkinter import ttk
from typing import Dict, Optional, Tuple

# =============================================================================
# COLOR PALETTE
# =============================================================================
# WCAG AA compliant contrast ratios (minimum 4.5:1 for normal text, 3:1 for large)

class Colors:
    """Application color palette."""
    
    # --- Primary Colors ---
    # Deep navy: Professional foundation, high contrast
    PRIMARY = "#1A2744"
    PRIMARY_LIGHT = "#2D3E5C"
    PRIMARY_DARK = "#0F1829"
    
    # Electric blue: Primary action color (WCAG AA on white)
    ACCENT = "#0066CC"
    ACCENT_HOVER = "#0052A3"
    ACCENT_ACTIVE = "#003D7A"
    ACCENT_DISABLED = "#99BBE6"
    
    # --- Secondary Colors ---
    # Warm gray: Secondary text, borders
    SECONDARY = "#5C6977"
    SECONDARY_LIGHT = "#8A95A6"
    SECONDARY_DARK = "#3D4852"
    
    # --- Backgrounds ---
    # Clean white to deep navy gradient for depth
    BG_PRIMARY = "#FFFFFF"
    BG_SECONDARY = "#F5F7FA"
    BG_TERTIARY = "#E8ECF1"
    BG_CANVAS = "#FAFBFD"
    
    # --- Semantic Colors ---
    # Success: Green (WCAG AA on white)
    SUCCESS = "#1E7A3E"
    SUCCESS_LIGHT = "#E8F5EC"
    
    # Warning: Amber
    WARNING = "#B86E00"
    WARNING_LIGHT = "#FFF4E5"
    
    # Error: Red (WCAG AA on white)
    ERROR = "#C53030"
    ERROR_LIGHT = "#FEE8E8"
    
    # Info: Blue
    INFO = "#1A56A3"
    INFO_LIGHT = "#E5EFFC"
    
    # --- Text Colors ---
    TEXT_PRIMARY = "#1A2744"       # Main text (17.3:1 on white)
    TEXT_SECONDARY = "#5C6977"       # Secondary text (7.2:1 on white)
    TEXT_DISABLED = "#A0AEB8"        # Disabled text
    TEXT_INVERSE = "#FFFFFF"        # Text on dark backgrounds
    
    # --- Border Colors ---
    BORDER = "#D1D9E6"
    BORDER_FOCUS = "#0066CC"         # Focus ring
    BORDER_HOVER = "#A0AEB8"


# =============================================================================
# TYPOGRAPHY
# =============================================================================

class Typography:
    """Typography system with refined font choices."""
    
    # --- Font Families ---
    # System fonts for cross-platform consistency
    FONT_PRIMARY = ("Segoe UI", "SF Pro Text", "system", "Arial")
    FONT_MONO = ("Consolas", "SF Mono", "Monaco", "Courier New")
    
    # --- Font Sizes (in points, converted to pixels via DPI) ---
    SIZE_H1 = 24          # Main headings
    SIZE_H2 = 20          # Section headings
    SIZE_H3 = 16          # Subsection headings
    SIZE_BODY = 11        # Primary body text
    SIZE_SMALL = 9        # Secondary text, labels
    SIZE_TINY = 8        # Micro text, hints
    
    # --- Font Weights ---
    WEIGHT_NORMAL = "normal"
    WEIGHT_BOLD = "bold"
    
    # --- Line Heights ---
    LINE_TIGHT = 1.2
    LINE_NORMAL = 1.5
    LINE_RELAXED = 1.8


# =============================================================================
# SPACING & LAYOUT
# =============================================================================

class Spacing:
    """Consistent spacing system based on 4px grid."""
    
    # Base unit
    UNIT = 4
    
    # Spacing scale
    XS = 4       # Tight spacing
    SM = 8       # Small spacing
    MD = 12      # Medium spacing
    LG = 16      # Large spacing
    XL = 24      # Extra large
    XXL = 32     # Section spacing
    XXXL = 48    # Major section spacing
    
    # --- Component Sizes ---
    BUTTON_HEIGHT = 32
    INPUT_HEIGHT = 28
    LABEL_HEIGHT = 20
    ICON_SMALL = 16
    ICON_MEDIUM = 20
    ICON_LARGE = 24
    
    # --- Border Radius ---
    RADIUS_SMALL = 4
    RADIUS_MEDIUM = 6
    RADIUS_LARGE = 8
    RADIUS_ROUND = 999
    
    # --- Border Widths ---
    BORDER_THIN = 1
    BORDER_MEDIUM = 2
    BORDER_THICK = 3


# =============================================================================
# THEME CONFIGURATION
# =============================================================================

class Theme:
    """Theme configuration and setup utilities."""
    
    @staticmethod
    def configure(root: tk.Tk) -> ttk.Style:
        """
        Configure ttk styles for the application.
        Returns the configured Style object.
        """
        style = ttk.Style()
        style.theme_use("clam")
        
        # --- General Frame Styles ---
        style.configure(
            ".",
            background=Colors.BG_PRIMARY,
            foreground=Colors.TEXT_PRIMARY,
            font=(Typography.FONT_PRIMARY[0], Typography.SIZE_BODY),
            borderwidth=1,
            relief="flat",
        )
        
        # --- Labelframe Styles ---
        style.configure(
            "Card.TLabelframe",
            background=Colors.BG_PRIMARY,
            foreground=Colors.TEXT_PRIMARY,
            bordercolor=Colors.BORDER,
            labeloutside=False,
            padding=(Spacing.MD, Spacing.MD),
        )
        style.configure(
            "Card.TLabelframe.Label",
            background=Colors.BG_PRIMARY,
            foreground=Colors.TEXT_PRIMARY,
            font=(Typography.FONT_PRIMARY[0], Typography.SIZE_BODY, "bold"),
            padding=(0, Spacing.SM),
        )
        
        # --- Button Styles ---
        style.configure(
            "TButton",
            background=Colors.BG_SECONDARY,
            foreground=Colors.TEXT_PRIMARY,
            bordercolor=Colors.BORDER,
            lightcolor=Colors.BG_SECONDARY,
            darkcolor=Colors.BG_TERTIARY,
            font=(Typography.FONT_PRIMARY[0], Typography.SIZE_BODY),
            padding=(Spacing.MD, Spacing.SM),
            relief="raised",
            borderwidth=1,
        )
        style.map(
            "TButton",
            background=[("hover", Colors.BG_TERTIARY), ("active", Colors.BORDER)],
            bordercolor=[("hover", Colors.BORDER_HOVER)],
            relief=[("pressed", "sunken")],
        )
        
        # --- Accent Button (Primary Action) ---
        style.configure(
            "Accent.TButton",
            background=Colors.ACCENT,
            foreground=Colors.TEXT_INVERSE,
            bordercolor=Colors.ACCENT,
            lightcolor=Colors.ACCENT_HOVER,
            darkcolor=Colors.ACCENT_ACTIVE,
            font=(Typography.FONT_PRIMARY[0], Typography.SIZE_BODY, "bold"),
            padding=(Spacing.LG, Spacing.SM),
            relief="raised",
            borderwidth=1,
        )
        style.map(
            "Accent.TButton",
            background=[
                ("hover", Colors.ACCENT_HOVER),
                ("active", Colors.ACCENT_ACTIVE),
                ("disabled", Colors.BG_TERTIARY),
            ],
            foreground=[
                ("disabled", Colors.TEXT_DISABLED),
            ],
            bordercolor=[
                ("disabled", Colors.BORDER),
                ("hover", Colors.ACCENT_HOVER),
            ],
            relief=[("pressed", "sunken")],
        )
        
        # --- Success Button ---
        style.configure(
            "Success.TButton",
            background=Colors.SUCCESS,
            foreground=Colors.TEXT_INVERSE,
            bordercolor=Colors.SUCCESS,
            lightcolor=Colors.SUCCESS_LIGHT,
            font=(Typography.FONT_PRIMARY[0], Typography.SIZE_BODY, "bold"),
            padding=(Spacing.LG, Spacing.SM),
        )
        style.map(
            "Success.TButton",
            background=[("hover", "#2A8A4E")],
        )
        
        # --- Warning Button ---
        style.configure(
            "Warning.TButton",
            background=Colors.WARNING,
            foreground=Colors.TEXT_INVERSE,
            font=(Typography.FONT_PRIMARY[0], Typography.SIZE_BODY, "bold"),
            padding=(Spacing.LG, Spacing.SM),
        )
        
        # --- Danger Button ---
        style.configure(
            "Danger.TButton",
            background=Colors.ERROR,
            foreground=Colors.TEXT_INVERSE,
            font=(Typography.FONT_PRIMARY[0], Typography.SIZE_BODY, "bold"),
            padding=(Spacing.LG, Spacing.SM),
        )
        style.map(
            "Danger.TButton",
            background=[("hover", "#A82828")],
        )
        
        # --- Entry Styles ---
        style.configure(
            "TEntry",
            fieldbackground=Colors.BG_PRIMARY,
            background=Colors.BG_PRIMARY,
            foreground=Colors.TEXT_PRIMARY,
            bordercolor=Colors.BORDER,
            lightcolor=Colors.BORDER,
            darkcolor=Colors.BORDER,
            borderwidth=1,
            padding=(Spacing.SM, Spacing.SM),
            insertcolor=Colors.TEXT_PRIMARY,
        )
        style.map(
            "TEntry",
            fieldbackground=[("hover", Colors.BG_PRIMARY)],
            bordercolor=[("focus", Colors.BORDER_FOCUS), ("hover", Colors.BORDER_HOVER)],
            lightcolor=[("focus", Colors.BORDER_FOCUS)],
        )
        
        # --- Text Area Styles ---
        style.configure(
            "TextArea.TFrame",
            background=Colors.BG_PRIMARY,
            bordercolor=Colors.BORDER,
            borderwidth=1,
            relief="solid",
        )
        
        # --- Combobox Styles ---
        style.configure(
            "TCombobox",
            fieldbackground=Colors.BG_PRIMARY,
            background=Colors.BG_PRIMARY,
            foreground=Colors.TEXT_PRIMARY,
            bordercolor=Colors.BORDER,
            lightcolor=Colors.BG_SECONDARY,
            darkcolor=Colors.BG_TERTIARY,
            arrowcolor=Colors.SECONDARY,
            font=(Typography.FONT_PRIMARY[0], Typography.SIZE_BODY),
            padding=(Spacing.SM, Spacing.SM),
        )
        style.map(
            "TCombobox",
            fieldbackground=[("hover", Colors.BG_PRIMARY)],
            bordercolor=[("focus", Colors.BORDER_FOCUS)],
            background=[("hover", Colors.BG_SECONDARY)],
        )
        
        # --- Spinbox Styles ---
        style.configure(
            "TSpinbox",
            fieldbackground=Colors.BG_PRIMARY,
            background=Colors.BG_PRIMARY,
            foreground=Colors.TEXT_PRIMARY,
            bordercolor=Colors.BORDER,
            lightcolor=Colors.BG_SECONDARY,
            darkcolor=Colors.BG_TERTIARY,
            arrowcolor=Colors.SECONDARY,
            font=(Typography.FONT_PRIMARY[0], Typography.SIZE_BODY),
            padding=(Spacing.SM, Spacing.SM),
        )
        style.map(
            "TSpinbox",
            bordercolor=[("focus", Colors.BORDER_FOCUS)],
        )
        
        # --- Checkbutton Styles ---
        style.configure(
            "TCheckbutton",
            background=Colors.BG_PRIMARY,
            foreground=Colors.TEXT_PRIMARY,
            font=(Typography.FONT_PRIMARY[0], Typography.SIZE_BODY),
            padding=(Spacing.SM, Spacing.XS),
        )
        style.map(
            "TCheckbutton",
            foreground=[("hover", Colors.TEXT_PRIMARY)],
        )
        
        # --- Radiobutton Styles ---
        style.configure(
            "TRadiobutton",
            background=Colors.BG_PRIMARY,
            foreground=Colors.TEXT_PRIMARY,
            font=(Typography.FONT_PRIMARY[0], Typography.SIZE_BODY),
            padding=(Spacing.SM, Spacing.XS),
        )
        
        # --- Label Styles ---
        style.configure(
            "TLabel",
            background=Colors.BG_PRIMARY,
            foreground=Colors.TEXT_PRIMARY,
            font=(Typography.FONT_PRIMARY[0], Typography.SIZE_BODY),
            padding=(0, 0),
        )
        
        style.configure(
            "Heading.TLabel",
            background=Colors.BG_PRIMARY,
            foreground=Colors.TEXT_PRIMARY,
            font=(Typography.FONT_PRIMARY[0], Typography.SIZE_H3, "bold"),
            padding=(0, Spacing.SM),
        )
        
        style.configure(
            "Subheading.TLabel",
            background=Colors.BG_PRIMARY,
            foreground=Colors.TEXT_SECONDARY,
            font=(Typography.FONT_PRIMARY[0], Typography.SIZE_BODY, "bold"),
            padding=(0, Spacing.XS),
        )
        
        style.configure(
            "Caption.TLabel",
            background=Colors.BG_PRIMARY,
            foreground=Colors.TEXT_SECONDARY,
            font=(Typography.FONT_PRIMARY[0], Typography.SIZE_SMALL),
            padding=(0, 0),
        )
        
        style.configure(
            "Hint.TLabel",
            background=Colors.BG_PRIMARY,
            foreground=Colors.TEXT_DISABLED,
            font=(Typography.FONT_PRIMARY[0], Typography.SIZE_TINY, "italic"),
        )
        
        # --- Treeview Styles ---
        style.configure(
            "Treeview",
            background=Colors.BG_PRIMARY,
            foreground=Colors.TEXT_PRIMARY,
            fieldbackground=Colors.BG_PRIMARY,
            bordercolor=Colors.BORDER,
            font=(Typography.FONT_PRIMARY[0], Typography.SIZE_BODY),
            rowheight=Spacing.LG + Spacing.XS,
        )
        style.configure(
            "Treeview.Heading",
            background=Colors.BG_SECONDARY,
            foreground=Colors.TEXT_PRIMARY,
            font=(Typography.FONT_PRIMARY[0], Typography.SIZE_BODY, "bold"),
            relief="flat",
        )
        style.map(
            "Treeview",
            background=[("selected", Colors.ACCENT)],
            foreground=[("selected", Colors.TEXT_INVERSE)],
        )
        # Row hover/alternate background
        style.configure(
            "Treeview.Row",
            background=Colors.BG_PRIMARY,
        )
        
        # --- Progressbar Styles ---
        style.configure(
            "Horizontal.TProgressbar",
            background=Colors.ACCENT,
            troughcolor=Colors.BG_TERTIARY,
            bordercolor=Colors.BORDER,
            borderwidth=0,
            thickness=Spacing.SM,
        )
        
        # --- Notebook (Tab) Styles ---
        style.configure(
            "TNotebook",
            background=Colors.BG_PRIMARY,
            borderwidth=0,
            relief="flat",
        )
        style.configure(
            "TNotebook.Tab",
            background=Colors.BG_SECONDARY,
            foreground=Colors.TEXT_SECONDARY,
            font=(Typography.FONT_PRIMARY[0], Typography.SIZE_BODY),
            padding=(Spacing.MD, Spacing.SM),
            borderwidth=0,
            relief="flat",
        )
        style.map(
            "TNotebook.Tab",
            background=[
                ("selected", Colors.BG_PRIMARY),
                ("active", Colors.BG_TERTIARY),
            ],
            foreground=[
                ("selected", Colors.TEXT_PRIMARY),
                ("active", Colors.TEXT_PRIMARY),
            ],
        )
        
        # --- Scrollbar Styles ---
        style.configure(
            "TScrollbar",
            background=Colors.BG_SECONDARY,
            troughcolor=Colors.BG_CANVAS,
            borderwidth=0,
            relief="flat",
            width=Spacing.SM + Spacing.XS,
        )
        
        # --- Separator Styles ---
        style.configure(
            "TSeparator",
            background=Colors.BORDER,
            borderwidth=0,
            thickness=1,
        )
        
        # --- Menu Styles ---
        style.configure(
            "TMenu",
            background=Colors.BG_PRIMARY,
            foreground=Colors.TEXT_PRIMARY,
            font=(Typography.FONT_PRIMARY[0], Typography.SIZE_BODY),
            borderwidth=1,
            padding=(Spacing.SM, Spacing.XS),
        )
        
        return style
    
    @staticmethod
    def apply_root_styles(root: tk.Tk) -> None:
        """Apply base styles to root window."""
        root.configure(bg=Colors.BG_PRIMARY)


# =============================================================================
# ACCESSIBILITY UTILITIES
# =============================================================================

class Accessibility:
    """Accessibility utilities for WCAG compliance."""
    
    # Focus indicator style - visible focus is essential
    FOCUS_OUTLINE_WIDTH = 2
    FOCUS_OUTLINE_COLOR = Colors.BORDER_FOCUS
    FOCUS_OUTLINE_OFFSET = 2
    
    @staticmethod
    def set_focus_indicator(widget, color: Optional[str] = None) -> None:
        """Configure a widget with visible focus indicator."""
        if color is None:
            color = Colors.BORDER_FOCUS
        try:
            widget.config(highlightthickness=Accessibility.FOCUS_OUTLINE_WIDTH)
            widget.config(highlightbackground=color)
            widget.config(highlightcolor=color)
        except Exception:
            pass
    
    @staticmethod
    def add_keyboard_navigation(widget) -> None:
        """Add keyboard navigation support to a widget."""
        # Tkinter handles most keyboard navigation automatically
        # This is a placeholder for custom implementations
        pass
    
    @staticmethod
    def get_aria_label(widget) -> str:
        """Get ARIA-like label for screen readers (Tkinter doesn't support ARIA)."""
        # Return tooltip or text that could serve as accessible name
        try:
            return widget.cget("text") or ""
        except Exception:
            return ""


# =============================================================================
# WIDGET HELPERS
# =============================================================================

def create_card(parent, title: Optional[str] = None, **kwargs) -> ttk.LabelFrame:
    """
    Create a styled card container with consistent padding.
    
    Parameters
    ----------
    parent : tk.Widget
        Parent widget
    title : str, optional
        Card title text
    **kwargs
        Additional ttk.LabelFrame options
        
    Returns
    -------
    ttk.LabelFrame
        Configured card widget
    """
    frame = ttk.LabelFrame(parent, text=title or "", style="Card.TLabelframe", **kwargs)
    return frame


def create_action_button(parent, text: str, command, style: str = "Accent.TButton", **kwargs) -> ttk.Button:
    """
    Create a styled action button.
    
    Parameters
    ----------
    parent : tk.Widget
        Parent widget
    text : str
        Button label
    command : callable
        Button command
    style : str
        Button style name
    **kwargs
        Additional ttk.Button options
        
    Returns
    -------
    ttk.Button
        Configured button
    """
    return ttk.Button(parent, text=text, command=command, style=style, **kwargs)


def create_form_field(parent, label: str, widget: ttk.Widget, **kwargs) -> ttk.Frame:
    """
    Create a form field with label aligned to widget.
    
    Parameters
    ----------
    parent : tk.Widget
        Parent widget
    label : str
        Field label text
    widget : ttk.Widget
        Input widget to align
    **kwargs
        Layout options
        
    Returns
    -------
    ttk.Frame
        Container with label and widget
    """
    container = ttk.Frame(parent, **kwargs)
    label_widget = ttk.Label(container, text=label, style="TLabel")
    label_widget.pack(side="left", padx=(0, Spacing.SM))
    widget.pack(side="left", fill="x", expand=True)
    return container


# =============================================================================
# EXPORTS
# =============================================================================

__all__ = [
    "Colors",
    "Typography", 
    "Spacing",
    "Theme",
    "Accessibility",
    "create_card",
    "create_action_button",
    "create_form_field",
]