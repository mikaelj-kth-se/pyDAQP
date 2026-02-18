from __future__ import annotations

EXIT_SOFT_OPTIMAL = 2
EXIT_OPTIMAL = 1
EXIT_INFEASIBLE = -1
EXIT_CYCLE = -2
EXIT_UNBOUNDED = -3
EXIT_ITERLIMIT = -4
EXIT_NONCONVEX = -5
EXIT_OVERDETERMINED_INITIAL = -6


STATUS_TO_EXIT = {
    "optimal": EXIT_OPTIMAL,
    "soft_optimal": EXIT_SOFT_OPTIMAL,
    "infeasible": EXIT_INFEASIBLE,
    "cycling": EXIT_CYCLE,
    "unbounded": EXIT_UNBOUNDED,
    "max_iter": EXIT_ITERLIMIT,
    "prox_max_iter": EXIT_ITERLIMIT,
    "nonconvex": EXIT_NONCONVEX,
    "overdetermined_initial": EXIT_OVERDETERMINED_INITIAL,
}

EXIT_TO_STATUS = {v: k for k, v in STATUS_TO_EXIT.items()}


def status_to_exit(status: str) -> int:
    return STATUS_TO_EXIT.get(status, EXIT_ITERLIMIT)


def exit_to_status(exit_flag: int) -> str:
    return EXIT_TO_STATUS.get(int(exit_flag), "max_iter")
