"""Model of Play: how a team plays in each phase, measured against the rest of its league.

    core             constants, prepare_events, sequences, carries, xG proxy, roles, build_all
    lineup           role usage, most common XI, substitutes
    buildup          1.1 Build-up: episodes, losses, passing-network widget, chapter
    progression      1.2 Progression
    finishing        1.3 Finishing (xGOT, box entries, crosses, shot creation)
    att_transition   2   Attacking Transition
    report           standalone HTML report: write_report, REPORT_STRUCTURE, note templates
    update           weekly snapshot and change report
    role_names.json  role names learnt from league-average positions per (formation, slot)
"""
