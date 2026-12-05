"""Data Quality & Integrity Audit tab."""

from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

from .theme import metric_card


def render_data_quality(
    quality: dict[str, Any],
    issues: pd.DataFrame,
    import_notes: list[str],
    clean_df: pd.DataFrame,
) -> None:
    """Render comprehensive dataset audit counters, contiguity breakdown, and issue log."""
    st.markdown("### Data Integrity & Sequence Contiguity Audit")

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        metric_card("Rows Inspected", f"{quality.get('rows_uploaded', 0):,}")
    with c2:
        metric_card("Usable Records (N)", f"{quality.get('rows_usable', 0):,}", delta=f"Quality: {quality.get('quality_score', 0.0)}%")
    with c3:
        metric_card(
            "Duplicate / Conflicts",
            f"{quality.get('duplicate_periods_count', 0):,}",
            delta=f"{quality.get('conflicting_duplicates_count', 0):,} value conflict(s)",
        )
    with c4:
        metric_card(
            "Missing Sequence IDs",
            f"{quality.get('missing_periods_count', 0):,}",
            delta=f"{quality.get('contiguous_segments', 1):,} contiguous seg(s)",
        )

    c5, c6, c7, c8 = st.columns(4)
    c5.metric("Contiguous Transitions", f"{quality.get('effective_transitions', 0):,}")
    c6.metric("Big/Small Mismatches", f"{quality.get('big_small_mismatches_count', 0):,}")
    c7.metric("Invalid Colour Rows", f"{quality.get('invalid_colour_tokens_count', 0):,}")
    c8.metric("Sort Order Method", str(quality.get("sort_method", "unknown")))

    channels = quality.get("channels_present") or []
    if len(channels) > 1:
        st.warning(
            f"⚠️ Active dataframe spans multiple channels ({', '.join(channels)}). "
            "Sequential transitions and streaks are reset across channel boundaries, "
            "and statistical pooling across heterogeneous channels should be avoided."
        )
    elif channels:
        st.caption(f"Isolated channel scope: `{channels[0]}` · {quality.get('mapping_note', '')}")

    if import_notes:
        with st.expander("Normalization Notes", expanded=True):
            for note in import_notes:
                st.write(f"- {note}")

    st.divider()
    st.markdown("#### Issue & Gap Registry")
    if isinstance(issues, pd.DataFrame) and not issues.empty:
        st.dataframe(issues, width="stretch", hide_index=True)
    else:
        st.success("Zero validation errors, sequence gaps, or value conflicts detected.")

    with st.expander("Preview Validated Records (Latest 100)", expanded=False):
        if isinstance(clean_df, pd.DataFrame) and not clean_df.empty:
            st.dataframe(clean_df.tail(100), width="stretch", hide_index=True)
        else:
            st.info("No validated records to display.")
