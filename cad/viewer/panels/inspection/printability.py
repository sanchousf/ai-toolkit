"""3D Printability Diagnostics & Auto-Orientation section (including async print check)."""

from __future__ import annotations
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple, Type, Union
from cad.core.analysis import (
    find_optimal_print_orientation,
    PrinterBedSpec,
    PRINTER_PRESETS,
)
from cad.viewer._compat import dpg, analyze_printability
from ..base import PanelSection


class PrintabilityPanelMixin(PanelSection):
    """3D Printability Diagnostics & Auto-Orientation section (including async print check)."""
    section_order = 10
    section_headers = {"header_printability_ui": True}

    def build_section_ui(self) -> None:
        self._setup_ui_printability()

    def _setup_ui_printability(self) -> None:
        """Build 3D Printability Diagnostics & Auto-Orientation panel."""
        with dpg.collapsing_header(label="🖨  3D Printability & Auto-Orientation", tag="header_printability_ui", default_open=True):
            printer_items = [spec.name for spec in PRINTER_PRESETS.values()]
            default_printer = printer_items[0] if printer_items else "[NONE]"
            try:
                from cad.core.config import get_printer_bed
                saved_bed = self._editor_settings.get("printer_bed")
                cfg_bed = saved_bed or get_printer_bed(config_dir=self._config_dir, config_file=self._config_file)
                resolved_bed = PrinterBedSpec.from_name_or_dimensions(cfg_bed)
                if resolved_bed.name not in printer_items:
                    printer_items.append(resolved_bed.name)
                default_printer = resolved_bed.name
            except Exception:
                pass
            if not printer_items:
                printer_items = ["[NONE]"]
            with dpg.group(horizontal=True):
                dpg.add_text("Printer Bed:")
                dpg.add_combo(
                    items=printer_items,
                    default_value=default_printer,
                    width=220,
                    tag="combo_printer_bed",
                    callback=lambda s, v: self._save_editor_setting("printer_bed", str(v)),
                )
            with dpg.group(horizontal=True):
                dpg.add_button(label="Print Check", tag="btn_print_check", width=175, callback=self.run_printability_check)
                dpg.add_button(label="Auto-Orient", tag="btn_auto_orient", width=175, callback=self.run_auto_orient)
            with dpg.group(tag="group_print_check_loading", horizontal=True, show=False):
                dpg.add_loading_indicator(
                    tag="spinner_print_check",
                    circle_count=7,
                    radius=1.3,
                    speed=1.6,
                    color=(255, 210, 100, 255),
                    secondary_color=(120, 95, 45, 160),
                )
                dpg.add_text("Analyzing printability...", tag="text_print_check_status", color=(255, 210, 100, 255))
            with dpg.group(horizontal=True):
                dpg.add_text("Watertight: ")
                dpg.add_text("-", tag="text_print_watertight", color=(180, 180, 180, 255))
            with dpg.group(horizontal=True):
                dpg.add_text("Manifold: ")
                dpg.add_text("-", tag="text_print_manifold", color=(180, 180, 180, 255))
            with dpg.group(horizontal=True):
                dpg.add_text("Floating Objects: ")
                dpg.add_text("-", tag="text_print_floating", color=(180, 180, 180, 255))
            with dpg.group(horizontal=True):
                dpg.add_text("Bed Fit: ")
                dpg.add_text("-", tag="text_print_bed_fit", color=(180, 180, 180, 255))
            with dpg.group(horizontal=True):
                dpg.add_text("Overhang Area: ")
                dpg.add_text("-", tag="text_print_overhang", color=(255, 200, 100, 255))
            with dpg.group(horizontal=True):
                dpg.add_text("Support Vol: ")
                dpg.add_text("-", tag="text_print_support_vol", color=(255, 180, 120, 255))
            with dpg.group(horizontal=True):
                dpg.add_text("Bed Contact: ")
                dpg.add_text("-", tag="text_print_contact", color=(120, 230, 150, 255))

    def _set_print_check_ui_running(self, running: bool, elapsed_s: float = 0.0) -> None:
        """Update Print Check button label/enabled state and spinner row while analysis runs."""
        try:
            if running:
                elapsed_txt = f"{elapsed_s:.1f}s"
                if dpg.does_item_exist("btn_print_check"):
                    dpg.configure_item("btn_print_check", label=f"Checking... ({elapsed_txt})", enabled=False)
                if dpg.does_item_exist("group_print_check_loading"):
                    dpg.configure_item("group_print_check_loading", show=True)
                if dpg.does_item_exist("text_print_check_status"):
                    dpg.set_value("text_print_check_status", f"Analyzing printability... ({elapsed_txt})")
            else:
                if dpg.does_item_exist("btn_print_check"):
                    dpg.configure_item("btn_print_check", label="Print Check", enabled=True)
                if dpg.does_item_exist("group_print_check_loading"):
                    dpg.configure_item("group_print_check_loading", show=False)
        except Exception:
            pass

    def _apply_printability_report(self, report: Any) -> None:
        """Apply a completed PrintabilityReport to the diagnostics panel widgets."""
        if dpg.does_item_exist("text_print_watertight"):
            dpg.set_value("text_print_watertight", f"{'PASS (Watertight)' if report.is_watertight else 'FAIL (Open Edges)'}")
            dpg.configure_item("text_print_watertight", color=(120, 230, 150, 255) if report.is_watertight else (255, 90, 90, 255))
        if dpg.does_item_exist("text_print_manifold"):
            if report.is_manifold:
                dpg.set_value("text_print_manifold", "PASS (Manifold)")
                dpg.configure_item("text_print_manifold", color=(120, 230, 150, 255))
            else:
                nm_cnt = getattr(report, "non_manifold_edges_count", 0)
                msg = f"FAIL ({nm_cnt} non-manifold)" if nm_cnt > 0 else "FAIL (Non-manifold)"
                dpg.set_value("text_print_manifold", msg)
                dpg.configure_item("text_print_manifold", color=(255, 90, 90, 255))
        if dpg.does_item_exist("text_print_floating"):
            flt_cnt = getattr(report, "floating_objects_count", 0)
            comp_cnt = getattr(report, "component_count", 1)
            if flt_cnt == 0:
                dpg.set_value("text_print_floating", "PASS (1 solid shell)")
                dpg.configure_item("text_print_floating", color=(120, 230, 150, 255))
            else:
                dpg.set_value("text_print_floating", f"WARN ({flt_cnt} floating / {comp_cnt} shells)")
                dpg.configure_item("text_print_floating", color=(255, 190, 90, 255))
        if dpg.does_item_exist("text_print_bed_fit"):
            dpg.set_value("text_print_bed_fit", f"{'FITS BED' if report.fits_bed else 'EXCEEDS BED'}")
            dpg.configure_item("text_print_bed_fit", color=(120, 230, 150, 255) if report.fits_bed else (255, 90, 90, 255))
        if dpg.does_item_exist("text_print_overhang"):
            dpg.set_value("text_print_overhang", f"{report.overhang_area_mm2:.1f} mm² ({report.overhang_percentage:.1f}%)")
        if dpg.does_item_exist("text_print_support_vol"):
            dpg.set_value("text_print_support_vol", f"{report.estimated_support_volume_mm3:.1f} mm³")
        if dpg.does_item_exist("text_print_contact"):
            dpg.set_value("text_print_contact", f"{report.bed_contact_area_mm2:.1f} mm²")
        print("\n" + report.summary_text() + "\n")

    def _poll_async_print_check(self) -> None:
        """Advance running indicator and apply completed background printability check on main thread."""
        if not getattr(self, "_print_check_running", False):
            return
        ready: Optional[Dict[str, Any]] = None
        with self._print_check_lock:
            if self._print_check_result is not None:
                ready = self._print_check_result
                self._print_check_result = None
                self._print_check_running = False

        if ready is not None:
            self._set_print_check_ui_running(False)
            if ready.get("error") is not None:
                err_msg = f"Print Check failed: {ready['error']}"
                self.status_message = err_msg
                if dpg.does_item_exist("text_status"):
                    dpg.set_value("text_status", err_msg)
                    dpg.configure_item("text_status", color=(255, 90, 90, 255))
            elif ready.get("report") is not None:
                self._apply_printability_report(ready["report"])
                elapsed_s = float(ready.get("elapsed_s", 0.0))
                self.status_message = f"Print Check complete ({elapsed_s:.2f}s)"
                if dpg.does_item_exist("text_status"):
                    dpg.set_value("text_status", self.status_message)
                    dpg.configure_item("text_status", color=(120, 230, 150, 255))
            return

        elapsed = max(0.0, time.perf_counter() - getattr(self, "_print_check_start_time", time.perf_counter()))
        self._set_print_check_ui_running(True, elapsed_s=elapsed)

    def run_printability_check(self, sender: Optional[str] = None, app_data: Optional[Any] = None) -> None:
        """Analyze active model for 3D printability and update diagnostics UI (non-blocking in GUI)."""
        model = self.get_model_safe()
        if model is None:
            return
        bed_choice = dpg.get_value("combo_printer_bed") if dpg.does_item_exist("combo_printer_bed") else "bambu"

        if not getattr(self, "_gui_running", False):
            report = analyze_printability(model, bed_spec=bed_choice)
            self._apply_printability_report(report)
            return

        with self._print_check_lock:
            if self._print_check_running:
                return
            self._print_check_running = True
            self._print_check_start_time = time.perf_counter()
            self._print_check_result = None

        self._set_print_check_ui_running(True, elapsed_s=0.0)

        def _worker() -> None:
            t0 = time.perf_counter()
            try:
                report = analyze_printability(model, bed_spec=bed_choice)
                res: Dict[str, Any] = {"report": report, "error": None, "elapsed_s": time.perf_counter() - t0}
            except Exception as exc:
                res = {"report": None, "error": exc, "elapsed_s": time.perf_counter() - t0}
            with self._print_check_lock:
                self._print_check_result = res

        threading.Thread(target=_worker, name="PrintCheckWorker", daemon=True).start()

    def run_auto_orient(self, sender: Optional[str] = None, app_data: Optional[Any] = None) -> None:
        """Find optimal print orientation and apply to model."""
        model = self.get_model_safe()
        if model is None:
            return
        bed_choice = dpg.get_value("combo_printer_bed") if dpg.does_item_exist("combo_printer_bed") else "bambu"
        _, new_model, report = find_optimal_print_orientation(model, bed_spec=bed_choice)
        if self.active_scene:
            self.active_scene.model = new_model
        self.rebuild_scene_objects_tree(new_model)
        self.renderer.mark_dirty(reload_geometry=True)
        self.run_printability_check()


__all__ = ["PrintabilityPanelMixin"]
