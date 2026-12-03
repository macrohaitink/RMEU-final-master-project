"""Helpers shared by every module of the tool.

    io          load_season (one parquet per match), qualifier helpers (QUALS, EVENT_TYPES)
    pqlite      pure-Python parquet reader, used when pyarrow is missing
    plotting    plotly pitch, segments, points, zone heatmaps, browser-side click scripts (SCRIPTS, show)
    display     show_table, league-context strips, composite_scores, fig_profile_map
"""
