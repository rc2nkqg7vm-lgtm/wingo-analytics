"""Checksummed Backups & Automated Isolated Disaster-Recovery Verification."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import logging
import os
from pathlib import Path
import shutil
import tempfile
from typing import Any, Optional
import uuid

import duckdb

from database.connection import (
    checkpoint_db,
    get_db_path,
    get_live_parquet_path,
    get_snapshot_manifest_path,
    invalidate_db_watermark,
    ipc_lock,
    scoped_connection,
)
from database.schema import initialize_schema
from services.system_monitor import inc_counter

logger = logging.getLogger(__name__)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65_536), b""):
            h.update(chunk)
    return h.hexdigest()


class BackupDRManager:
    """Creates SHA-256 verified DuckDB + Parquet backups and runs automated isolated restore drills."""

    def __init__(
        self,
        db_path: Optional[str | Path] = None,
        backup_root: Optional[str | Path] = None,
    ) -> None:
        self.db_path = Path(db_path).resolve() if db_path is not None else get_db_path()
        self.backup_root = (
            Path(backup_root).resolve()
            if backup_root is not None
            else self.db_path.parent.parent / "backups" / "dr_snapshots"
        )

    def create_backup(
        self,
        *,
        notes: Optional[str] = None,
        auto_prune: bool = True,
        max_snapshots: int = 7,
    ) -> dict[str, Any]:
        if not self.db_path.exists():
            raise FileNotFoundError(f"DuckDB file does not exist: {self.db_path}")
        self.backup_root.mkdir(parents=True, exist_ok=True)

        from database.connection import ipc_lock

        ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        backup_id = f"bkp_{ts}_{uuid.uuid4().hex[:6]}"
        snap_dir = self.backup_root / backup_id
        snap_dir.mkdir(parents=True, exist_ok=True)

        # Hold advisory lock across checkpoint + consistent copy (no silent unlocked fallback)
        dest_db = snap_dir / self.db_path.name
        records_count = 0
        with ipc_lock(self.db_path, timeout=15.0):
            checkpoint_db(self.db_path)
            with scoped_connection(self.db_path, read_only=True, timeout=8.0) as conn:
                try:
                    cnt_rows = conn.execute("SELECT COUNT(*) FROM records").fetchall()
                    row = cnt_rows[0] if cnt_rows else None
                    records_count = int(row[0]) if row else 0
                except Exception:
                    records_count = 0
            shutil.copy2(self.db_path, dest_db)

        files_meta: list[dict[str, Any]] = [
            {
                "relpath": dest_db.name,
                "size_bytes": dest_db.stat().st_size,
                "sha256": _sha256_file(dest_db),
            }
        ]

        live_pq = get_live_parquet_path(self.db_path)
        live_manifest = get_snapshot_manifest_path(self.db_path)
        for extra_p in (live_pq, live_manifest):
            if extra_p is not None and extra_p.exists():
                out_extra = snap_dir / extra_p.name
                shutil.copy2(extra_p, out_extra)
                files_meta.append(
                    {
                        "relpath": extra_p.name,
                        "size_bytes": out_extra.stat().st_size,
                        "sha256": _sha256_file(out_extra),
                    }
                )

        parquet_src = self.db_path.parent.parent / "parquet"
        if parquet_src.exists():
            pq_dest = snap_dir / "parquet"
            pq_dest.mkdir(parents=True, exist_ok=True)
            for pf in sorted(parquet_src.glob("*.parquet")):
                out_pf = pq_dest / pf.name
                shutil.copy2(pf, out_pf)
                files_meta.append(
                    {
                        "relpath": f"parquet/{pf.name}",
                        "size_bytes": out_pf.stat().st_size,
                        "sha256": _sha256_file(out_pf),
                    }
                )

        manifest_raw = json.dumps({"backup_id": backup_id, "records_count": records_count, "files": files_meta}, sort_keys=True)
        sha256_manifest = hashlib.sha256(manifest_raw.encode("utf-8")).hexdigest()
        manifest = {
            "backup_id": backup_id,
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "source_db_path": str(self.db_path),
            "duckdb_size_bytes": dest_db.stat().st_size,
            "records_count": records_count,
            "files": files_meta,
            "sha256_manifest": sha256_manifest,
            "notes": notes,
        }
        (snap_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

        with scoped_connection(self.db_path, read_only=False, timeout=8.0) as conn:
            initialize_schema(conn)
            conn.execute(
                """
                INSERT INTO backup_history (
                    backup_id, backup_path, sha256_manifest, duckdb_size_bytes,
                    records_count, verified_restore, notes
                )
                VALUES (?, ?, ?, ?, ?, FALSE, ?)
                """,
                [backup_id, str(snap_dir), sha256_manifest, int(dest_db.stat().st_size), int(records_count), notes],
            )
        inc_counter("backup_runs_total")
        if auto_prune and max_snapshots > 0:
            try:
                self.prune_old_backups(keep_count=max_snapshots)
            except Exception:
                pass
        return manifest

    def _resolve_snapshot_dir(self, backup_id_or_path: str | Path) -> Path:
        root_resolved = self.backup_root.resolve()
        raw_str = str(backup_id_or_path).strip()
        if not raw_str:
            raise FileNotFoundError("Empty backup identifier.")
        cand = Path(raw_str)
        candidates = [self.backup_root / raw_str] if not cand.is_absolute() else [cand]
        if cand.is_absolute():
            candidates.append(self.backup_root / cand.name)
        for c in candidates:
            try:
                resolved = c.resolve()
            except OSError:
                continue
            if resolved != root_resolved and resolved.is_relative_to(root_resolved) and resolved.exists() and resolved.is_dir():
                return resolved
        raise FileNotFoundError(f"Backup snapshot not found within backup_root: '{backup_id_or_path}'")

    def verify_restore_integrity(self, backup_id_or_path: str | Path) -> dict[str, Any]:
        """Verify SHA-256 checksums and test restoring into an isolated temp directory."""
        snap_dir = self._resolve_snapshot_dir(backup_id_or_path)
        snap_root = snap_dir.resolve()
        manifest_path = snap_dir / "manifest.json"
        if not manifest_path.exists():
            raise FileNotFoundError(f"Missing manifest.json in '{snap_dir}'")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

        mismatches: list[str] = []
        # 0. Verify canonical manifest hash integrity
        expected_manifest_raw = json.dumps(
            {
                "backup_id": manifest.get("backup_id"),
                "records_count": manifest.get("records_count"),
                "files": manifest.get("files", []),
            },
            sort_keys=True,
        )
        expected_manifest_sha = hashlib.sha256(expected_manifest_raw.encode("utf-8")).hexdigest()
        if str(manifest.get("sha256_manifest", "")) != expected_manifest_sha:
            mismatches.append("sha256_manifest_mismatch")

        # 1. Checksum every archived artifact (strictly confined to snap_dir)
        for entry in manifest.get("files", []):
            rel = str(entry.get("relpath", ""))
            target = (snap_dir / rel).resolve()
            if not target.is_relative_to(snap_root) or not rel:
                mismatches.append(f"invalid_relpath:{rel}")
                continue
            if not target.exists():
                mismatches.append(f"missing:{rel}")
                continue
            actual = _sha256_file(target)
            if actual != str(entry.get("sha256", "")):
                mismatches.append(f"sha_mismatch:{rel}")

        if mismatches:
            return {
                "verified": False,
                "backup_id": manifest.get("backup_id"),
                "mismatches": mismatches,
                "restored_records_count": 0,
            }

        # 2. Automated isolated restore drill into temp dir
        db_filename = Path(str(manifest["source_db_path"])).name
        snap_db = (snap_dir / db_filename).resolve()
        if not snap_db.is_relative_to(snap_root) or not snap_db.exists():
            raise FileNotFoundError(f"Missing snapshot DuckDB '{db_filename}' inside '{snap_dir}'")
        restored_count = 0
        tables_found: list[str] = []
        with tempfile.TemporaryDirectory(prefix="wingo_restore_drill_") as tmpdir:
            drill_db = Path(tmpdir) / db_filename
            shutil.copy2(snap_db, drill_db)
            conn = duckdb.connect(str(drill_db), read_only=True)
            try:
                tables_found = [
                    str(r[0])
                    for r in conn.execute(
                        "SELECT table_name FROM information_schema.tables WHERE table_schema='main'"
                    ).fetchall()
                ]
                if "records" in tables_found:
                    r_rows = conn.execute("SELECT COUNT(*) FROM records").fetchall()
                    r = r_rows[0] if r_rows else None
                    restored_count = int(r[0]) if r else 0
            finally:
                conn.close()

        expected_count = int(manifest.get("records_count", 0))
        count_match = restored_count == expected_count
        verified = bool(not mismatches and count_match)

        if verified and self.db_path.exists():
            try:
                with scoped_connection(self.db_path, read_only=False, timeout=5.0) as conn:
                    conn.execute(
                        "UPDATE backup_history SET verified_restore = TRUE WHERE backup_id = ?",
                        [str(manifest.get("backup_id"))],
                    )
            except Exception:
                pass

        return {
            "verified": verified,
            "backup_id": manifest.get("backup_id"),
            "files_verified": len(manifest.get("files", [])),
            "expected_records_count": expected_count,
            "restored_records_count": restored_count,
            "tables_found": tables_found,
            "sha256_manifest": manifest.get("sha256_manifest"),
            "mismatches": mismatches,
        }

    def restore_backup(self, backup_id_or_path: str | Path, *, confirm_restore: bool = False) -> dict[str, Any]:
        """Explicitly gated database restore (always takes a pre-restore safety snapshot first)."""
        if not confirm_restore:
            raise PermissionError("Explicit confirm_restore=True is required to overwrite the live database.")

        check = self.verify_restore_integrity(backup_id_or_path)
        if not check.get("verified"):
            raise RuntimeError(f"Backup failed pre-restore integrity drill: {check}")

        snap_dir = self._resolve_snapshot_dir(backup_id_or_path)
        manifest = json.loads((snap_dir / "manifest.json").read_text(encoding="utf-8"))
        snap_db = (snap_dir / Path(str(manifest["source_db_path"])).name).resolve()
        if not snap_db.is_relative_to(snap_dir.resolve()) or not snap_db.exists():
            raise FileNotFoundError(f"Snapshot DB not found in '{snap_dir}'")

        tmp_target = self.db_path.with_suffix(".duckdb.restoring")
        shutil.copy2(snap_db, tmp_target)

        pre_snap = None
        if self.db_path.exists():
            try:
                pre_snap = self.create_backup(notes=f"pre_restore_safety_before_{check['backup_id']}", auto_prune=False)
            except Exception as pre_err:
                logger.warning(
                    "Pre-restore live backup skipped (%s); copying raw file before restore",
                    pre_err,
                )
                try:
                    self.backup_root.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(
                        self.db_path,
                        self.backup_root / f"corrupt_pre_restore_{check['backup_id']}.duckdb.bak",
                    )
                except OSError:
                    pass

        with ipc_lock(self.db_path, timeout=8.0):
            os.replace(tmp_target, self.db_path)
            wal_path = self.db_path.with_name(f"{self.db_path.name}.wal")
            if wal_path.exists():
                try:
                    wal_path.unlink()
                except OSError:
                    pass
        invalidate_db_watermark(self.db_path)
        return {
            "restored": True,
            "backup_id": check["backup_id"],
            "pre_restore_backup_id": pre_snap["backup_id"] if pre_snap else None,
            "records_count": check["restored_records_count"],
        }

    def list_backups(self, limit: int = 50) -> list[dict[str, Any]]:
        if self.db_path.exists():
            try:
                with scoped_connection(self.db_path, read_only=True, timeout=5.0) as conn:
                    tbl_rows = conn.execute(
                        "SELECT COUNT(*) FROM information_schema.tables WHERE table_name = 'backup_history'"
                    ).fetchall()
                    row = tbl_rows[0] if tbl_rows else None
                    if row and int(row[0]) > 0:
                        df = conn.execute(
                            """
                            SELECT backup_id, backup_path, sha256_manifest, duckdb_size_bytes,
                                   records_count, verified_restore, created_at, notes
                            FROM backup_history
                            ORDER BY created_at DESC
                            LIMIT ?
                            """,
                            [int(limit)],
                        ).fetchdf()
                        if not df.empty:
                            return df.to_dict(orient="records")
            except Exception:
                pass
        # Fallback to manifest directory scan
        out: list[dict[str, Any]] = []
        for mp in sorted(self.backup_root.glob("bkp_*/manifest.json"), reverse=True)[:limit]:
            try:
                out.append(json.loads(mp.read_text(encoding="utf-8")))
            except Exception:
                continue
        return out

    def prune_old_backups(self, keep_count: int = 7) -> list[str]:
        """Prune historical valid snapshots exceeding keep_count and remove empty failed dirs."""
        if not self.backup_root.exists():
            return []
        pruned: list[str] = []
        valid_snaps: list[Path] = []
        for p in self.backup_root.iterdir():
            if not p.is_dir() or not p.name.startswith("bkp_"):
                continue
            if not (p / "manifest.json").exists():
                shutil.rmtree(p, ignore_errors=True)
                pruned.append(p.name)
            else:
                valid_snaps.append(p)
        snap_dirs = sorted(valid_snaps, key=lambda p: p.stat().st_mtime, reverse=True)
        for stale in snap_dirs[keep_count:]:
            try:
                shutil.rmtree(stale, ignore_errors=True)
                pruned.append(stale.name)
            except Exception:
                pass
        return pruned
