import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# ============================================================
# CREDIT STATE SPACE
# ============================================================
#
# Home Credit bureau_balance STATUS:
#
# 0 = no delinquency
# 1 = 1-30 days past due
# 2 = 31-60 days past due
# 3 = 61-90 days past due
# 4 = 91-120 days past due
# 5 = 120+ days past due / sold / written off
#
# State 5 is used as a DEFAULT / CHARGE-OFF PROXY.
# Once state 5 is reached, it is treated as absorbing.
# ============================================================

STATE_NAMES = {
    0: "Performing / Current",
    1: "Watchlist / Early Delinquency",
    2: "Elevated Risk",
    3: "High Risk",
    4: "Non-Performing / Severe Risk",
    5: "Default / Charge-off Proxy",
}

STATE_SIZE = len(STATE_NAMES)
STATES = list(range(STATE_SIZE))
DEFAULT_STATE = 5


# ============================================================
# MODEL PARAMETERS
# ============================================================

# The forgetting rate is no longer fixed.
#
# A clean history receives a smaller lambda and therefore
# forgets old observations more quickly.
#
# A bad history receives a lambda closer to 1 and therefore
# keeps older observations alive for longer.
LAMBDA_MIN = 0.60
LAMBDA_MAX = 0.98

# Recency weighting used when two adaptive histories
# are compared with each other.
SIM_DECAY = 0.70

# Dissimilarity components.
MATCH_WEIGHT = 0.25
LENGTH_WEIGHT = 0.10

# Gaussian-kernel bandwidth.
SIGMA = 0.20

# Tiny smoothing so every state keeps a non-zero probability.
SMOOTHING = 1e-6

# A small directional correction.
#
# This does not replace the kernel probability.
# It only nudges a nearly ambiguous forecast toward the
# direction in which the account has historically moved.
DIRECTION_STRENGTH = 0.35
DIRECTION_DECAY = 0.80

# Train/test split.
TEST_FRACTION = 0.20
RANDOM_SEED = 42


# ============================================================
# HOME CREDIT DATA CLEANING
# ============================================================

STATUS_TO_STATE = {
    "0": 0,
    "1": 1,
    "2": 2,
    "3": 3,
    "4": 4,
    "5": 5,
}


def load_home_credit_bureau_balance(
    file_path,
    nrows=None,
):
    """
    Load and clean Home Credit bureau_balance.csv.

    Returned columns:

        customer_id
        source_account_id
        time
        state
        original_month

    Notes
    -----
    - source_account_id is SK_ID_BUREAU, so it is a credit
      account and not yet the person-level SK_ID_CURR.
    - C means the account is closed, so the trajectory is
      censored at the first C.
    - X is unknown and is removed.
    - Missing months split the account into separate paths.
    - The trajectory is stopped at first state 5.
    """

    data = pd.read_csv(
        file_path,
        usecols=[
            "SK_ID_BUREAU",
            "MONTHS_BALANCE",
            "STATUS",
        ],
        dtype={
            "SK_ID_BUREAU": "int64",
            "MONTHS_BALANCE": "int32",
            "STATUS": "string",
        },
        nrows=nrows,
    )

    data["STATUS"] = (
        data["STATUS"]
        .str.strip()
    )

    # --------------------------------------------------------
    # ONE OBSERVATION PER ACCOUNT-MONTH
    # --------------------------------------------------------

    data = data.drop_duplicates(
        subset=[
            "SK_ID_BUREAU",
            "MONTHS_BALANCE",
        ],
        keep="last",
    )

    data = (
        data.sort_values(
            [
                "SK_ID_BUREAU",
                "MONTHS_BALANCE",
            ]
        )
        .reset_index(drop=True)
    )

    # --------------------------------------------------------
    # CENSOR AT FIRST OBSERVED CLOSURE
    # --------------------------------------------------------

    first_closed_month = (
        data.loc[
            data["STATUS"] == "C"
        ]
        .groupby(
            "SK_ID_BUREAU"
        )["MONTHS_BALANCE"]
        .min()
        .rename(
            "first_closed_month"
        )
    )

    data = data.join(
        first_closed_month,
        on="SK_ID_BUREAU",
    )

    data = data[
        data["first_closed_month"].isna()
        |
        (
            data["MONTHS_BALANCE"]
            <
            data["first_closed_month"]
        )
    ].copy()

    # --------------------------------------------------------
    # KEEP ONLY STATES 0,...,5
    # --------------------------------------------------------

    data = data[
        data["STATUS"].isin(
            STATUS_TO_STATE
        )
    ].copy()

    data["state"] = (
        data["STATUS"]
        .map(
            STATUS_TO_STATE
        )
        .astype(
            "int8"
        )
    )

    # --------------------------------------------------------
    # SPLIT WHEN MONTHS ARE MISSING
    # --------------------------------------------------------

    data = (
        data.sort_values(
            [
                "SK_ID_BUREAU",
                "MONTHS_BALANCE",
            ]
        )
        .reset_index(drop=True)
    )

    data["new_segment"] = (
        data.groupby(
            "SK_ID_BUREAU"
        )["MONTHS_BALANCE"]
        .diff()
        .ne(1)
    )

    data["segment"] = (
        data.groupby(
            "SK_ID_BUREAU"
        )["new_segment"]
        .cumsum()
        .astype(
            "int32"
        )
    )

    # --------------------------------------------------------
    # STOP AFTER FIRST DEFAULT-PROXY EVENT
    # --------------------------------------------------------

    first_default_month = (
        data.loc[
            data["state"]
            == DEFAULT_STATE
        ]
        .groupby(
            [
                "SK_ID_BUREAU",
                "segment",
            ]
        )["MONTHS_BALANCE"]
        .min()
        .rename(
            "first_default_month"
        )
    )

    data = data.join(
        first_default_month,
        on=[
            "SK_ID_BUREAU",
            "segment",
        ],
    )

    data = data[
        data["first_default_month"].isna()
        |
        (
            data["MONTHS_BALANCE"]
            <=
            data["first_default_month"]
        )
    ].copy()

    # --------------------------------------------------------
    # STANDARD FORMAT USED BY THE MODEL
    # --------------------------------------------------------

    data["source_account_id"] = (
        data["SK_ID_BUREAU"]
    )

    data["customer_id"] = (
        data[
            "SK_ID_BUREAU"
        ].astype(str)
        + "_"
        + data[
            "segment"
        ].astype(str)
    )

    data["time"] = (
        data.groupby(
            "customer_id"
        )
        .cumcount()
        .astype(
            "int32"
        )
    )

    data["original_month"] = (
        data["MONTHS_BALANCE"]
    )

    # Need at least two observations to observe a transition.
    trajectory_size = (
        data.groupby(
            "customer_id"
        )["state"]
        .transform(
            "size"
        )
    )

    data = data[
        trajectory_size >= 2
    ].copy()

    return (
        data[
            [
                "customer_id",
                "source_account_id",
                "time",
                "state",
                "original_month",
            ]
        ]
        .sort_values(
            [
                "customer_id",
                "time",
            ]
        )
        .reset_index(drop=True)
    )


# ============================================================
# RANDOM DECAY PARAMETER FROM THE REALISED HISTORY
# ============================================================

def history_severity(history):
    """
    Severity statistic used only to determine lambda_n.

    It uses three simple features of the realised history:

    1. average severity,
    2. worst state ever reached,
    3. fraction of months in state 2 or worse.

    Every term lies in [0,1], hence so does S_n.
    """

    if not history:
        raise ValueError(
            "History cannot be empty."
        )

    history_array = np.asarray(
        history,
        dtype=float,
    )

    mean_severity = (
        history_array.mean()
        / DEFAULT_STATE
    )

    maximum_severity = (
        history_array.max()
        / DEFAULT_STATE
    )

    bad_month_fraction = float(
        np.mean(
            history_array >= 2
        )
    )

    severity = (
        0.60
        * mean_severity
        +
        0.25
        * maximum_severity
        +
        0.15
        * bad_month_fraction
    )

    return float(
        np.clip(
            severity,
            0.0,
            1.0,
        )
    )


def adaptive_lambda(history):
    """
    Lambda_n is a function of the realised history.

        lambda_n
        =
        lambda_min
        +
        (lambda_max - lambda_min) S_n.

    Therefore:

        clean history  -> lambda_n closer to lambda_min
        bad history    -> lambda_n closer to lambda_max

    Since lambda_n depends on X_0,...,X_n, it changes from
    one realised account history to another.
    """

    severity = history_severity(
        history
    )

    return (
        LAMBDA_MIN
        +
        (
            LAMBDA_MAX
            -
            LAMBDA_MIN
        )
        * severity
    )


# ============================================================
# BADNESS AND ADAPTIVE MEMORY
# ============================================================

def badness_score(history):
    """
    Recency-weighted historical badness

                sum lambda_n^r X_(n-r)
        B_n = -----------------------------
              5 sum lambda_n^r.

    The important difference from the old model is that
    lambda_n now depends on the realised history.
    """

    if not history:
        raise ValueError(
            "History cannot be empty."
        )

    decay = adaptive_lambda(
        history
    )

    numerator = 0.0
    denominator = 0.0

    for age, credit_state in enumerate(
        reversed(history)
    ):

        weight = (
            decay ** age
        )

        numerator += (
            weight
            * credit_state
        )

        denominator += (
            weight
            * DEFAULT_STATE
        )

    return (
        numerator
        /
        denominator
    )


def adaptive_memory(history):
    """
    Adaptive memory length

        N_n = 1 + floor(n B_n),

    where n = len(history) - 1.
    """

    n = (
        len(history)
        - 1
    )

    B_n = badness_score(
        history
    )

    return (
        1
        +
        int(
            n
            * B_n
        )
    )


def relevant_history(history):
    """
    Keep only the part of the realised history selected
    by adaptive memory.
    """

    N_n = adaptive_memory(
        history
    )

    return history[
        -N_n:
    ]


# ============================================================
# DIRECTION OF PAST MOVEMENT
# ============================================================

def directional_tendency(
    history,
    decay=DIRECTION_DECAY,
):
    """
    Measure whether the account has tended to move toward
    worse states or toward better states.

    Positive value:
        deterioration has dominated.

    Negative value:
        recovery has dominated.

    Zero:
        no directional evidence.

    Recent movements receive more weight.

    The score lies between -1 and 1.
    """

    if len(history) < 2:
        return 0.0

    signed_movement = 0.0
    total_movement = 0.0

    for age in range(
        len(history) - 1
    ):

        right_index = (
            len(history)
            - 1
            - age
        )

        left_index = (
            right_index
            - 1
        )

        change = (
            history[right_index]
            -
            history[left_index]
        )

        weight = (
            decay ** age
        )

        signed_movement += (
            weight
            * change
        )

        total_movement += (
            weight
            * abs(change)
        )

    if total_movement == 0:
        return 0.0

    return float(
        signed_movement
        /
        total_movement
    )


# ============================================================
# HISTORY DISSIMILARITY
# ============================================================

def history_distance(
    history_1,
    history_2,
    sim_decay=SIM_DECAY,
    match_weight=MATCH_WEIGHT,
    length_weight=LENGTH_WEIGHT,
):
    """
    Dissimilarity between two adaptive histories.

    Recent observations matter more.

    The comparison uses:

    - weighted distance between states,
    - exact matches,
    - difference in adaptive-memory length.
    """

    if (
        not history_1
        or not history_2
    ):
        raise ValueError(
            "Histories cannot be empty."
        )

    if not 0 < sim_decay <= 1:
        raise ValueError(
            "sim_decay must lie in (0,1]."
        )

    if (
        match_weight < 0
        or length_weight < 0
        or (
            match_weight
            + length_weight
            > 1
        )
    ):
        raise ValueError(
            "Invalid distance weights."
        )

    common_length = min(
        len(history_1),
        len(history_2),
    )

    weighted_state_distance = 0.0
    weighted_match_score = 0.0
    total_weight = 0.0

    for age in range(
        common_length
    ):

        weight = (
            sim_decay ** age
        )

        state_1 = (
            history_1[
                -1 - age
            ]
        )

        state_2 = (
            history_2[
                -1 - age
            ]
        )

        state_difference = (
            abs(
                state_1
                -
                state_2
            )
            /
            DEFAULT_STATE
        )

        weighted_state_distance += (
            weight
            * state_difference
        )

        if (
            state_1
            == state_2
        ):
            weighted_match_score += (
                weight
            )

        total_weight += (
            weight
        )

    state_distance = (
        weighted_state_distance
        /
        total_weight
    )

    match_score = (
        weighted_match_score
        /
        total_weight
    )

    length_distance = (
        abs(
            len(history_1)
            -
            len(history_2)
        )
        /
        max(
            len(history_1),
            len(history_2),
        )
    )

    state_weight = (
        1
        -
        match_weight
        -
        length_weight
    )

    return (
        state_weight
        * state_distance
        +
        match_weight
        * (
            1
            -
            match_score
        )
        +
        length_weight
        * length_distance
    )


def similarity_weight(
    distance,
    sigma=SIGMA,
):
    """
    Gaussian similarity kernel

                   -d^2
        w(d) = exp(------).
                  2s^2
    """

    if sigma <= 0:
        raise ValueError(
            "sigma must be positive."
        )

    return math.exp(
        -(
            distance ** 2
        )
        /
        (
            2
            * sigma ** 2
        )
    )


# ============================================================
# TRAIN / TEST SPLIT
# ============================================================

def split_by_account(
    data,
    test_fraction=TEST_FRACTION,
    seed=RANDOM_SEED,
):
    """
    Split complete bureau accounts into train and test sets.

    No source_account_id appears in both sets.
    """

    if not 0 < test_fraction < 1:
        raise ValueError(
            "test_fraction must lie in (0,1)."
        )

    account_ids = (
        data[
            "source_account_id"
        ]
        .drop_duplicates()
        .to_numpy(
            copy=True
        )
    )

    if len(account_ids) < 2:
        raise ValueError(
            "At least two accounts are required."
        )

    rng = np.random.default_rng(
        seed
    )

    rng.shuffle(
        account_ids
    )

    number_test = max(
        1,
        int(
            len(account_ids)
            * test_fraction
        ),
    )

    number_test = min(
        number_test,
        len(account_ids) - 1,
    )

    test_ids = (
        account_ids[
            :number_test
        ]
    )

    train_ids = (
        account_ids[
            number_test:
        ]
    )

    train_data = data[
        data[
            "source_account_id"
        ].isin(
            train_ids
        )
    ].copy()

    test_data = data[
        data[
            "source_account_id"
        ].isin(
            test_ids
        )
    ].copy()

    return (
        train_data,
        test_data,
    )


# ============================================================
# COMPRESSED TRAINING HISTORIES
# ============================================================

def build_one_step_kernel_table(
    data,
):
    """
    For every adaptive history seen in training, store the
    number of times the next state was 0,...,5.

    Identical adaptive histories are pooled together.
    """

    table = {}

    sorted_data = data.sort_values(
        [
            "customer_id",
            "time",
        ]
    )

    for _, trajectory in sorted_data.groupby(
        "customer_id",
        sort=False,
    ):

        states = (
            trajectory["state"]
            .astype(int)
            .tolist()
        )

        history = []

        for i in range(
            len(states) - 1
        ):

            current_state = (
                states[i]
            )

            next_state = (
                states[
                    i + 1
                ]
            )

            history.append(
                current_state
            )

            if (
                current_state
                == DEFAULT_STATE
            ):
                break

            key = tuple(
                relevant_history(
                    history
                )
            )

            if key not in table:
                table[key] = np.zeros(
                    STATE_SIZE,
                    dtype=np.int64,
                )

            table[key][
                next_state
            ] += 1

    return table


# ============================================================
# BASE KERNEL PROBABILITIES
# ============================================================

def estimate_base_probabilities(
    target_history,
    one_step_table,
    probability_cache=None,
):
    """
    Estimate the next-state probability distribution from
    similar adaptive histories in the training data.

    This is the probability before the small directional
    correction is applied.
    """

    if not one_step_table:
        raise ValueError(
            "Training table is empty."
        )

    if (
        target_history[-1]
        == DEFAULT_STATE
    ):

        probabilities = np.zeros(
            STATE_SIZE,
            dtype=float,
        )

        probabilities[
            DEFAULT_STATE
        ] = 1.0

        return probabilities

    target_relevant = (
        relevant_history(
            target_history
        )
    )

    cache_key = tuple(
        target_relevant
    )

    if (
        probability_cache is not None
        and cache_key
        in probability_cache
    ):
        return (
            probability_cache[
                cache_key
            ].copy()
        )

    contribution = np.full(
        STATE_SIZE,
        SMOOTHING,
        dtype=float,
    )

    total_weight = (
        STATE_SIZE
        * SMOOTHING
    )

    for (
        old_history_tuple,
        next_counts,
    ) in one_step_table.items():

        old_history = list(
            old_history_tuple
        )

        distance = (
            history_distance(
                target_relevant,
                old_history,
            )
        )

        weight = (
            similarity_weight(
                distance
            )
        )

        contribution += (
            weight
            * next_counts
        )

        total_weight += (
            weight
            * next_counts.sum()
        )

    probabilities = (
        contribution
        /
        total_weight
    )

    if (
        probability_cache
        is not None
    ):
        probability_cache[
            cache_key
        ] = probabilities.copy()

    return probabilities


# ============================================================
# SMALL DIRECTIONAL CORRECTION
# ============================================================

def direction_adjusted_probabilities(
    history,
    base_probabilities,
    strength=DIRECTION_STRENGTH,
):
    """
    Apply a small tilt to the kernel probabilities.

    If two directions have almost equal probability, past
    movement can gently break the ambiguity.

    The correction is small because the state displacement
    is divided by DEFAULT_STATE.

    The probabilities are renormalised after the adjustment.
    """

    if (
        history[-1]
        == DEFAULT_STATE
    ):
        return (
            base_probabilities.copy()
        )

    tendency = directional_tendency(
        history
    )

    current_state = (
        history[-1]
    )

    adjusted = np.zeros(
        STATE_SIZE,
        dtype=float,
    )

    for state_id in STATES:

        normalised_displacement = (
            state_id
            -
            current_state
        ) / DEFAULT_STATE

        directional_factor = math.exp(
            strength
            * tendency
            * normalised_displacement
        )

        adjusted[
            state_id
        ] = (
            base_probabilities[
                state_id
            ]
            * directional_factor
        )

    total = adjusted.sum()

    if total <= 0:
        return (
            base_probabilities.copy()
        )

    return (
        adjusted
        /
        total
    )


def adaptive_next_probabilities(
    history,
    one_step_table,
    probability_cache=None,
):
    """
    Complete one-step adaptive probability distribution.

    Step 1:
        choose lambda_n from the realised history.

    Step 2:
        choose adaptive memory N_n.

    Step 3:
        compare the retained history with training histories.

    Step 4:
        apply the small directional correction.
    """

    base_probabilities = (
        estimate_base_probabilities(
            history,
            one_step_table,
            probability_cache,
        )
    )

    return (
        direction_adjusted_probabilities(
            history,
            base_probabilities,
        )
    )


# ============================================================
# MULTI-PATH FORECAST FROM ONE INITIAL HISTORY
# ============================================================

def simulate_future_path(
    initial_history,
    one_step_table,
    forecast_months,
    rng,
    probability_cache=None,
):
    """
    Simulate one complete future path.

    The simulated state is appended to the predicted history.
    Therefore lambda_n, B_n and N_n are recalculated along
    each realised simulated path.

    This is the point where lambda_n really behaves as a
    random variable on the predicted history realisation.
    """

    history = list(
        initial_history
    )

    future = []

    for _ in range(
        forecast_months
    ):

        if (
            history[-1]
            == DEFAULT_STATE
        ):

            next_state = (
                DEFAULT_STATE
            )

        else:

            probabilities = (
                adaptive_next_probabilities(
                    history,
                    one_step_table,
                    probability_cache,
                )
            )

            next_state = int(
                rng.choice(
                    STATES,
                    p=probabilities,
                )
            )

        history.append(
            next_state
        )

        future.append(
            next_state
        )

    return future


def simulate_many_future_paths(
    initial_history,
    one_step_table,
    forecast_months,
    simulations=300,
    seed=RANDOM_SEED,
):
    """
    Simulate many predicted future paths.

    We do not graph only the state with highest probability.

    Instead, at every future month we keep:

        mean predicted state,
        median predicted state,
        10% prediction level,
        90% prediction level.

    The mean predicted state uses the whole simulated
    distribution and can therefore move continuously between
    the discrete credit states 0,...,5.
    """

    if simulations < 1:
        raise ValueError(
            "simulations must be positive."
        )

    rng = np.random.default_rng(
        seed
    )

    probability_cache = {}

    simulated_paths = np.zeros(
        (
            simulations,
            forecast_months,
        ),
        dtype=int,
    )

    for simulation in range(
        simulations
    ):

        simulated_paths[
            simulation
        ] = (
            simulate_future_path(
                initial_history,
                one_step_table,
                forecast_months,
                rng,
                probability_cache,
            )
        )

    mean_path = (
        simulated_paths.mean(
            axis=0
        )
    )

    median_path = (
        np.median(
            simulated_paths,
            axis=0,
        )
    )

    lower_path = (
        np.quantile(
            simulated_paths,
            0.10,
            axis=0,
        )
    )

    upper_path = (
        np.quantile(
            simulated_paths,
            0.90,
            axis=0,
        )
    )

    return {
        "simulated_paths":
            simulated_paths,

        "mean_path":
            mean_path,

        "median_path":
            median_path,

        "lower_path":
            lower_path,

        "upper_path":
            upper_path,
    }


# ============================================================
# FIND HELD-OUT ACCOUNTS WITH THE REQUESTED HISTORY LENGTH
# ============================================================

def collect_forecast_cases(
    test_data,
    initial_history_length,
    history_tolerance,
    forecast_months,
):
    """
    Find honest held-out forecasting cases.

    The initial observed history must have length inside

        initial_history_length +/- history_tolerance.

    The account must then have enough real future states to
    compare with the predicted path.

    If the real path reaches state 5 before the requested
    future length, state 5 is extended because it is treated
    as absorbing.
    """

    lower_length = max(
        1,
        initial_history_length
        -
        history_tolerance,
    )

    upper_length = (
        initial_history_length
        +
        history_tolerance
    )

    cases = []

    for (
        source_account_id,
        account_data,
    ) in test_data.groupby(
        "source_account_id",
        sort=False,
    ):

        account_candidates = []

        for (
            trajectory_id,
            trajectory,
        ) in account_data.groupby(
            "customer_id",
            sort=False,
        ):

            trajectory = (
                trajectory.sort_values(
                    "time"
                )
            )

            states = (
                trajectory["state"]
                .astype(int)
                .tolist()
            )

            original_months = (
                trajectory[
                    "original_month"
                ]
                .astype(int)
                .tolist()
            )

            for cutoff in range(
                len(states) - 1
            ):

                history = (
                    states[
                        :cutoff + 1
                    ]
                )

                history_length = (
                    len(history)
                )

                if not (
                    lower_length
                    <=
                    history_length
                    <=
                    upper_length
                ):
                    continue

                if (
                    history[-1]
                    == DEFAULT_STATE
                ):
                    continue

                observed_future = (
                    states[
                        cutoff + 1:
                        cutoff + 1
                        + forecast_months
                    ]
                )

                if (
                    len(observed_future)
                    ==
                    forecast_months
                ):

                    evaluation_future = (
                        list(
                            observed_future
                        )
                    )

                elif (
                    observed_future
                    and
                    observed_future[-1]
                    == DEFAULT_STATE
                ):

                    evaluation_future = (
                        list(
                            observed_future
                        )
                        +
                        [
                            DEFAULT_STATE
                        ]
                        * (
                            forecast_months
                            -
                            len(
                                observed_future
                            )
                        )
                    )

                else:
                    continue

                candidate = {
                    "source_account_id":
                        int(
                            source_account_id
                        ),

                    "trajectory_id":
                        trajectory_id,

                    "cutoff":
                        int(
                            cutoff
                        ),

                    "cutoff_original_month":
                        int(
                            original_months[
                                cutoff
                            ]
                        ),

                    "history":
                        list(
                            history
                        ),

                    "history_length":
                        history_length,

                    "history_length_distance":
                        abs(
                            history_length
                            -
                            initial_history_length
                        ),

                    "actual_future":
                        list(
                            evaluation_future
                        ),

                    "initial_lambda":
                        adaptive_lambda(
                            history
                        ),

                    "initial_badness":
                        badness_score(
                            history
                        ),

                    "initial_memory":
                        adaptive_memory(
                            history
                        ),

                    "initial_direction":
                        directional_tendency(
                            history
                        ),
                }

                account_candidates.append(
                    candidate
                )

        if not account_candidates:
            continue

        closest_distance = min(
            candidate[
                "history_length_distance"
            ]
            for candidate
            in account_candidates
        )

        closest_cases = [
            candidate
            for candidate
            in account_candidates
            if candidate[
                "history_length_distance"
            ]
            ==
            closest_distance
        ]

        # If there are several equally close cutoffs, keep
        # the earliest one. This uses no future outcome.
        chosen = min(
            closest_cases,
            key=lambda item:
                item["cutoff"],
        )

        cases.append(
            chosen
        )

    return cases


# ============================================================
# CHOOSE A RANGE OF CLEAN AND RISKY HISTORIES TO DISPLAY
# ============================================================

def select_diverse_cases(
    cases,
    number_of_accounts,
):
    """
    Select cases spread across the initial badness range.

    This avoids drawing twenty almost identical all-zero
    histories when the data are heavily concentrated in
    state 0.

    Selection uses only the information already visible at
    the forecasting cutoff.
    """

    if not cases:
        return []

    ordered = sorted(
        cases,
        key=lambda item:
            item[
                "initial_badness"
            ],
    )

    if (
        number_of_accounts == 0
        or number_of_accounts
        >= len(ordered)
    ):
        return ordered

    positions = np.linspace(
        0,
        len(ordered) - 1,
        number_of_accounts,
    )

    indices = np.unique(
        np.round(
            positions
        ).astype(int)
    )

    selected = [
        ordered[index]
        for index
        in indices
    ]

    return selected


# ============================================================
# SIMPLE PATH COMPARISON
# ============================================================

def compare_predicted_and_real_path(
    case,
    forecast_result,
):
    """
    Simple measures of how far the predicted mean state is
    from the real state.

    These are intentionally kept easy to interpret.
    """

    actual = np.asarray(
        case[
            "actual_future"
        ],
        dtype=float,
    )

    predicted = np.asarray(
        forecast_result[
            "mean_path"
        ],
        dtype=float,
    )

    gap = (
        predicted
        -
        actual
    )

    absolute_gap = (
        np.abs(
            gap
        )
    )

    return {
        "average_absolute_state_gap":
            float(
                absolute_gap.mean()
            ),

        "maximum_absolute_state_gap":
            float(
                absolute_gap.max()
            ),

        "average_signed_state_gap":
            float(
                gap.mean()
            ),

        "fraction_within_half_state":
            float(
                np.mean(
                    absolute_gap
                    <= 0.5
                )
            ),

        "fraction_within_one_state":
            float(
                np.mean(
                    absolute_gap
                    <= 1.0
                )
            ),
    }


# ============================================================
# PLOT ONE ACCOUNT
# ============================================================

def plot_one_account(
    case,
    forecast_result,
    output_folder,
):
    """
    Plot the real future state against the adaptive predicted
    mean state.

    The shaded region contains the middle 80% of simulated
    paths at each future month.
    """

    actual = np.asarray(
        case[
            "actual_future"
        ],
        dtype=float,
    )

    mean_path = np.asarray(
        forecast_result[
            "mean_path"
        ],
        dtype=float,
    )

    lower_path = np.asarray(
        forecast_result[
            "lower_path"
        ],
        dtype=float,
    )

    upper_path = np.asarray(
        forecast_result[
            "upper_path"
        ],
        dtype=float,
    )

    months = np.arange(
        1,
        len(actual) + 1,
    )

    plt.figure(
        figsize=(10, 5.5)
    )

    plt.plot(
        months,
        actual,
        marker="o",
        linewidth=2,
        label="Real credit state",
    )

    plt.plot(
        months,
        mean_path,
        marker="o",
        linewidth=2,
        label="Adaptive predicted mean state",
    )

    plt.fill_between(
        months,
        lower_path,
        upper_path,
        alpha=0.18,
        label="Middle 80% of simulated paths",
    )

    plt.yticks(
        STATES
    )

    plt.ylim(
        -0.2,
        5.2,
    )

    plt.xlabel(
        "Months after forecasting begins"
    )

    plt.ylabel(
        "Credit state"
    )

    plt.title(
        "Account "
        f"{case['source_account_id']}  |  "
        f"history={case['history_length']} months  |  "
        f"lambda={case['initial_lambda']:.3f}  |  "
        f"memory={case['initial_memory']}"
    )

    plt.grid(
        alpha=0.20
    )

    plt.legend()

    plt.tight_layout()

    file_name = (
        f"account_"
        f"{case['source_account_id']}_"
        f"{case['trajectory_id']}.png"
    )

    output_path = (
        output_folder
        /
        file_name
    )

    plt.savefig(
        output_path,
        dpi=160,
        bbox_inches="tight",
    )

    plt.close()

    return output_path


# ============================================================
# PLOT THE AVERAGE OVER ALL SELECTED ACCOUNTS
# ============================================================

def plot_average_over_accounts(
    path_rows,
    output_folder,
):
    """
    Average the real and predicted state over all selected
    accounts at each forecast month.
    """

    path_data = pd.DataFrame(
        path_rows
    )

    average_data = (
        path_data.groupby(
            "forecast_month",
            as_index=False,
        )
        .agg(
            average_real_state=(
                "actual_state",
                "mean",
            ),
            average_predicted_state=(
                "predicted_mean_state",
                "mean",
            ),
        )
    )

    plt.figure(
        figsize=(10, 5.5)
    )

    plt.plot(
        average_data[
            "forecast_month"
        ],
        average_data[
            "average_real_state"
        ],
        marker="o",
        linewidth=2,
        label="Average real state",
    )

    plt.plot(
        average_data[
            "forecast_month"
        ],
        average_data[
            "average_predicted_state"
        ],
        marker="o",
        linewidth=2,
        label="Average adaptive predicted state",
    )

    plt.ylim(
        -0.2,
        5.2,
    )

    plt.xlabel(
        "Months after forecasting begins"
    )

    plt.ylabel(
        "Average credit state"
    )

    plt.title(
        "Average real path vs adaptive predicted path"
    )

    plt.grid(
        alpha=0.20
    )

    plt.legend()

    plt.tight_layout()

    output_path = (
        output_folder
        /
        "average_all_selected_accounts.png"
    )

    plt.savefig(
        output_path,
        dpi=160,
        bbox_inches="tight",
    )

    plt.close()

    return output_path


# ============================================================
# RUN MANY HELD-OUT CUSTOMER GRAPHS
# ============================================================

def run_graph_backtest(
    selected_cases,
    one_step_table,
    forecast_months,
    simulations,
    output_folder,
):
    """
    Forecast and graph every selected held-out account.
    """

    output_folder.mkdir(
        parents=True,
        exist_ok=True,
    )

    customer_rows = []
    path_rows = []

    total_accounts = len(
        selected_cases
    )

    for number, case in enumerate(
        selected_cases,
        start=1,
    ):

        forecast_result = (
            simulate_many_future_paths(
                initial_history=
                    case["history"],
                one_step_table=
                    one_step_table,
                forecast_months=
                    forecast_months,
                simulations=
                    simulations,
                seed=
                    RANDOM_SEED
                    + number,
            )
        )

        comparison = (
            compare_predicted_and_real_path(
                case,
                forecast_result,
            )
        )

        graph_path = (
            plot_one_account(
                case,
                forecast_result,
                output_folder,
            )
        )

        customer_rows.append(
            {
                "source_account_id":
                    case[
                        "source_account_id"
                    ],

                "trajectory_id":
                    case[
                        "trajectory_id"
                    ],

                "history_length":
                    case[
                        "history_length"
                    ],

                "initial_history":
                    str(
                        case[
                            "history"
                        ]
                    ),

                "initial_lambda":
                    case[
                        "initial_lambda"
                    ],

                "initial_badness":
                    case[
                        "initial_badness"
                    ],

                "initial_memory":
                    case[
                        "initial_memory"
                    ],

                "initial_direction":
                    case[
                        "initial_direction"
                    ],

                "actual_future":
                    str(
                        case[
                            "actual_future"
                        ]
                    ),

                "predicted_mean_path":
                    str(
                        np.round(
                            forecast_result[
                                "mean_path"
                            ],
                            3,
                        ).tolist()
                    ),

                "average_absolute_state_gap":
                    comparison[
                        "average_absolute_state_gap"
                    ],

                "maximum_absolute_state_gap":
                    comparison[
                        "maximum_absolute_state_gap"
                    ],

                "average_signed_state_gap":
                    comparison[
                        "average_signed_state_gap"
                    ],

                "fraction_within_half_state":
                    comparison[
                        "fraction_within_half_state"
                    ],

                "fraction_within_one_state":
                    comparison[
                        "fraction_within_one_state"
                    ],

                "graph_file":
                    str(
                        graph_path
                    ),
            }
        )

        for month_index in range(
            forecast_months
        ):

            path_rows.append(
                {
                    "source_account_id":
                        case[
                            "source_account_id"
                        ],

                    "trajectory_id":
                        case[
                            "trajectory_id"
                        ],

                    "forecast_month":
                        month_index + 1,

                    "actual_state":
                        case[
                            "actual_future"
                        ][month_index],

                    "predicted_mean_state":
                        float(
                            forecast_result[
                                "mean_path"
                            ][month_index]
                        ),

                    "predicted_median_state":
                        float(
                            forecast_result[
                                "median_path"
                            ][month_index]
                        ),

                    "predicted_10_percent_state":
                        float(
                            forecast_result[
                                "lower_path"
                            ][month_index]
                        ),

                    "predicted_90_percent_state":
                        float(
                            forecast_result[
                                "upper_path"
                            ][month_index]
                        ),
                }
            )

        print(
            f"Finished account "
            f"{number}/{total_accounts}: "
            f"{case['source_account_id']}  |  "
            f"average gap "
            f"{comparison['average_absolute_state_gap']:.3f}"
        )

    customer_results = pd.DataFrame(
        customer_rows
    )

    path_results = pd.DataFrame(
        path_rows
    )

    average_graph_path = (
        plot_average_over_accounts(
            path_rows,
            output_folder,
        )
    )

    return (
        customer_results,
        path_results,
        average_graph_path,
    )


# ============================================================
# SIMPLE CONSOLE SUMMARY
# ============================================================

def print_simple_summary(
    customer_results,
    path_results,
):
    """
    Print only quantities that are directly interpretable
    as distances between the predicted state and real state.
    """

    all_gaps = np.abs(
        path_results[
            "predicted_mean_state"
        ]
        -
        path_results[
            "actual_state"
        ]
    )

    signed_gaps = (
        path_results[
            "predicted_mean_state"
        ]
        -
        path_results[
            "actual_state"
        ]
    )

    print("\n")
    print("=" * 72)
    print("ADAPTIVE CREDIT-STATE PATH BACKTEST")
    print("=" * 72)

    print(
        "Accounts graphed:",
        len(
            customer_results
        )
    )

    print(
        "Total future months compared:",
        len(
            path_results
        )
    )

    print(
        "\nAverage absolute distance from real state:",
        f"{all_gaps.mean():.4f}"
    )

    print(
        "Median absolute distance from real state:",
        f"{all_gaps.median():.4f}"
    )

    print(
        "Largest observed distance from real state:",
        f"{all_gaps.max():.4f}"
    )

    print(
        "\nPredictions within 0.5 state of reality:",
        f"{100 * np.mean(all_gaps <= 0.5):.2f}%"
    )

    print(
        "Predictions within 1 state of reality:",
        f"{100 * np.mean(all_gaps <= 1.0):.2f}%"
    )

    print(
        "\nAverage signed gap:",
        f"{signed_gaps.mean():.4f}"
    )

    if signed_gaps.mean() > 0:
        print(
            "The model is slightly more pessimistic "
            "than reality on average."
        )

    elif signed_gaps.mean() < 0:
        print(
            "The model is slightly more optimistic "
            "than reality on average."
        )

    else:
        print(
            "The model has no average upward or downward bias."
        )

    print(
        "\nAverage initial lambda:",
        f"{customer_results['initial_lambda'].mean():.4f}"
    )

    print(
        "Average initial adaptive memory:",
        f"{customer_results['initial_memory'].mean():.2f}",
        "months"
    )

    print("\n--- ACCOUNT-LEVEL DISTANCES ---")

    display_columns = [
        "source_account_id",
        "history_length",
        "initial_lambda",
        "initial_badness",
        "initial_memory",
        "initial_direction",
        "average_absolute_state_gap",
        "maximum_absolute_state_gap",
        "fraction_within_one_state",
    ]

    print(
        customer_results[
            display_columns
        ]
        .sort_values(
            "average_absolute_state_gap"
        )
        .to_string(
            index=False
        )
    )

    print("=" * 72)


# ============================================================
# MAIN PROGRAM
# ============================================================

if __name__ == "__main__":

    print(
        "Loading and cleaning real bureau-balance data..."
    )

    # Start with one million raw rows.
    #
    # Later this can be changed to nrows=None when the model
    # is ready for a full-data run.
    data = (
        load_home_credit_bureau_balance(
            "bureau_balance.csv",
            nrows=1_000_000,
        )
    )

    print(
        "\nReal data loaded."
    )

    print(
        "Cleaned rows:",
        len(data)
    )

    print(
        "Available bureau accounts:",
        data[
            "source_account_id"
        ].nunique()
    )

    # --------------------------------------------------------
    # USER SETTINGS
    # --------------------------------------------------------

    initial_history_length = int(
        input(
            "\nInitial observed history length "
            "in months (try 12 or 18): "
        )
    )

    history_tolerance = int(
        input(
            "Allowed history-length tolerance "
            "+/- months (try 2): "
        )
    )

    forecast_months = int(
        input(
            "How many future months should be predicted "
            "(try 12): "
        )
    )

    number_of_accounts = int(
        input(
            "How many held-out accounts should be graphed "
            "(try 10 or 20, 0 for all eligible): "
        )
    )

    simulations = int(
        input(
            "Simulated future paths per account "
            "(try 300): "
        )
    )

    if (
        initial_history_length
        < 1
    ):
        raise ValueError(
            "Initial history length must be positive."
        )

    if (
        history_tolerance
        < 0
    ):
        raise ValueError(
            "History tolerance cannot be negative."
        )

    if (
        forecast_months
        < 1
    ):
        raise ValueError(
            "Forecast months must be positive."
        )

    if (
        number_of_accounts
        < 0
    ):
        raise ValueError(
            "Number of accounts cannot be negative."
        )

    if (
        simulations
        < 1
    ):
        raise ValueError(
            "Simulations must be positive."
        )

    # --------------------------------------------------------
    # ACCOUNT-LEVEL TRAIN / TEST SPLIT
    # --------------------------------------------------------

    print(
        "\nSplitting complete bureau accounts "
        "into training and held-out sets..."
    )

    (
        train_data,
        test_data,
    ) = split_by_account(
        data,
        test_fraction=
            TEST_FRACTION,
        seed=
            RANDOM_SEED,
    )

    print(
        "Training accounts:",
        train_data[
            "source_account_id"
        ].nunique()
    )

    print(
        "Held-out accounts:",
        test_data[
            "source_account_id"
        ].nunique()
    )

    # --------------------------------------------------------
    # BUILD TRAINING HISTORIES
    # --------------------------------------------------------

    print(
        "\nBuilding adaptive training histories..."
    )

    one_step_table = (
        build_one_step_kernel_table(
            train_data
        )
    )

    print(
        "Unique adaptive histories:",
        len(
            one_step_table
        )
    )

    # --------------------------------------------------------
    # FIND TEST ACCOUNTS
    # --------------------------------------------------------

    print(
        "\nFinding held-out accounts with enough "
        "observed history and real future data..."
    )

    all_cases = (
        collect_forecast_cases(
            test_data,
            initial_history_length=
                initial_history_length,
            history_tolerance=
                history_tolerance,
            forecast_months=
                forecast_months,
        )
    )

    if not all_cases:
        raise ValueError(
            "No held-out account satisfies the requested "
            "history length and future length."
        )

    print(
        "Eligible held-out accounts:",
        len(
            all_cases
        )
    )

    selected_cases = (
        select_diverse_cases(
            all_cases,
            number_of_accounts,
        )
    )

    print(
        "Accounts selected for graphs:",
        len(
            selected_cases
        )
    )

    print(
        "\nInitial badness range among selected accounts:",
        f"{min(case['initial_badness'] for case in selected_cases):.4f}",
        "to",
        f"{max(case['initial_badness'] for case in selected_cases):.4f}"
    )

    # --------------------------------------------------------
    # FORECAST AND GRAPH
    # --------------------------------------------------------

    output_folder = Path(
        "adaptive_prediction_graphs"
    )

    print(
        "\nRunning adaptive path forecasts..."
    )

    (
        customer_results,
        path_results,
        average_graph_path,
    ) = run_graph_backtest(
        selected_cases=
            selected_cases,
        one_step_table=
            one_step_table,
        forecast_months=
            forecast_months,
        simulations=
            simulations,
        output_folder=
            output_folder,
    )

    # --------------------------------------------------------
    # SAVE TABLES
    # --------------------------------------------------------

    customer_file = (
        output_folder
        /
        "customer_summary.csv"
    )

    path_file = (
        output_folder
        /
        "month_by_month_predictions.csv"
    )

    customer_results.to_csv(
        customer_file,
        index=False,
    )

    path_results.to_csv(
        path_file,
        index=False,
    )

    # --------------------------------------------------------
    # PRINT SIMPLE RESULTS
    # --------------------------------------------------------

    print_simple_summary(
        customer_results,
        path_results,
    )

    print(
        "\nGraphs saved in:"
    )

    print(
        output_folder.resolve()
    )

    print(
        "\nAverage graph:"
    )

    print(
        average_graph_path.resolve()
    )

    print(
        "\nCustomer summary:"
    )

    print(
        customer_file.resolve()
    )

    print(
        "\nMonth-by-month predictions:"
    )

    print(
        path_file.resolve()
    )