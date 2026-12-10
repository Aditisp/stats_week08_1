# /// script
# requires-python = ">=3.13"
# dependencies = [
#     "altair==6.3.0",
#     "marimo>=0.26.1",
#     "numpy==2.5.5",
#     "pandas==3.1.2",
#     "pingouin==0.7.0",
#     "statsmodels==0.15.0",
# ]
# ///

import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    import pandas as pd
    import altair as alt
    import numpy as np
    import pingouin as pg
    import statsmodels.api as sm
    import statsmodels.formula.api as smf

    return alt, mo, np, pd, sm, smf


@app.cell
def _(pd):
    ### Load the public copy of the UCI Seoul Bike Sharing dataset
    url = "https://raw.githubusercontent.com/Andy403/Seoul_bike_rental/main/SeoulBikeData.csv"
    df = pd.read_csv(url, encoding="latin-1")
    return (df,)


@app.cell
def _(mo):
    # Display the group title and contributor names
    import marimo as _mo

    mo.md("""
    # Group 8 · Seoul’s shared bikes Dashboard

    **Contributors:** Humphrey Chiranda, Shakti Murugan, Aditi Parab
    """)


@app.cell
def _():
    # Check that the data loaded
    # df.shape
    return


@app.cell
def _(df, mo):
    #Keep only hours when the bike-sharing system was operating
    model_df = df.loc[df["Functioning Day"].eq("Yes")].copy()

    a = mo.md(
        f"**Operating hours kept:** {len(model_df):,}  \n"
        f"**Closed hours excluded:** {len(df) - len(model_df):,}"
    )
    return (model_df,)


@app.cell
def _(model_df, np, pd):
    ###Prepare the same predictors for both count models
    analysis_df = model_df.rename(
        columns={
            "Rented Bike Count": "rentals",
            "Hour": "hour",
            "Temperature(°C)": "temperature",
            "Humidity(%)": "humidity",
            "Wind speed (m/s)": "wind",
            "Rainfall(mm)": "rainfall",
            "Snowfall (cm)": "snowfall",
            "Seasons": "season",
        }
    )

    analysis_df["date"] = pd.to_datetime(analysis_df["Date"], format="%d/%m/%Y")

    # Holiday takes priority over Weekend; everything else is a Weekday
    analysis_df["day_type"] = np.select(
        [
            analysis_df["Holiday"].eq("Holiday"),
            analysis_df["date"].dt.dayofweek.ge(5),
        ],
        ["Holiday", "Weekend"],
        default="Weekday",
    )

    # Temperature is used, dew point is left out on purpose (almost the same information)
    analysis_df = analysis_df[
        ["rentals", "hour", "temperature", "humidity", "wind",
         "rainfall", "snowfall", "season", "day_type"]
    ]
    return (analysis_df,)


@app.cell
def _():
    # Quick check, delete before the final dashboard
    # analysis_df["day_type"].value_counts()
    return


@app.cell
def _(analysis_df, mo, np, sm, smf):
    # Fit the Poisson and negative binomial models with the same predictors

    from scipy.optimize import minimize_scalar as _minimize_scalar

    bike_formula = (
        "rentals ~ C(hour, Treatment(reference=8))"
        " + C(season, Treatment(reference='Spring'))"
        " + C(day_type, Treatment(reference='Weekday'))"
        " + temperature + humidity + wind + rainfall + snowfall"
    )

    poisson_fit = smf.glm(
        formula=bike_formula,
        data=analysis_df,
        family=sm.families.Poisson(),
    ).fit()


    def _fit_nb(alpha):
        return smf.glm(
            formula=bike_formula,
            data=analysis_df,
            family=sm.families.NegativeBinomial(alpha=alpha),
        ).fit(start_params=poisson_fit.params.to_numpy())


    def _negative_log_likelihood(log_alpha):
        fit = _fit_nb(float(np.exp(log_alpha)))
        if not fit.converged or not np.isfinite(fit.llf):
            return np.inf
        return -fit.llf


    _log_alpha_bounds = (-10.0, 3.0)
    _alpha_search = _minimize_scalar(
        _negative_log_likelihood,
        bounds=_log_alpha_bounds,
        method="bounded",
    )

    if (
        not _alpha_search.success
        or not np.isfinite(_alpha_search.fun)
        or min(abs(_alpha_search.x - bound) for bound in _log_alpha_bounds) < 0.001
    ):
        raise RuntimeError("Could not find a reliable interior estimate for alpha.")

    nb_alpha = float(np.exp(_alpha_search.x))
    nb_fit = _fit_nb(nb_alpha)

    c = mo.md(
        f"**Operating hours used:** {int(poisson_fit.nobs):,}  \n"
        f"**Poisson converged:** {poisson_fit.converged}  \n"
        f"**Negative binomial converged:** {nb_fit.converged}  \n"
        f"**Estimated α:** {nb_alpha:.4f}"
    )
    return nb_alpha, nb_fit, poisson_fit


@app.cell
def _(mo, nb_fit, np, pd, poisson_fit):
    #Convert model coefficients to rental multipliers and percentage changes

    _weather_labels = {
        "temperature": "Temperature · per 1°C warmer",
        "humidity": "Humidity · per 1 percentage point higher",
        "wind": "Wind speed · per 1 m/s faster",
        "rainfall": "Rainfall · per 1 mm more",
        "snowfall": "Snowfall · per 1 cm more",
    }


    def _effect_label(term):
        if term in _weather_labels:
            return _weather_labels[term]

        level = term.split("[T.", 1)[1].rstrip("]")
        if term.startswith("C(hour,"):
            return f"{int(level):02d}:00 vs 08:00"
        if term.startswith("C(season,"):
            return f"{level} vs Spring"
        return f"{level} vs regular weekday"


    _coef = pd.DataFrame(
        {
            "Poisson": poisson_fit.params,
            "Negative binomial": nb_fit.params,
        }
    ).drop(index="Intercept")

    effects_df = pd.DataFrame(
        {
            "Comparison": [_effect_label(term) for term in _coef.index],
            "Poisson multiplier": np.exp(_coef["Poisson"]),
            "Poisson change (%)": 100 * np.expm1(_coef["Poisson"]),
            "Negative binomial multiplier": np.exp(_coef["Negative binomial"]),
            "Negative binomial change (%)": 100 * np.expm1(_coef["Negative binomial"]),
        },
        index=_coef.index,
    ).reset_index(drop=True)

    d = mo.ui.table(effects_df.round(2), page_size=10, selection=None)
    return (effects_df,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    <!-- # What drives hourly rentals?

    - **Time of day.** Both models estimate about **87% fewer rentals at 04:00 than at 08:00**. At 18:00, Poisson estimates **14.5% more** rentals than at 08:00, while the negative binomial estimates **0.5% fewer**.
    - **Season and day type.** Both models estimate fewer rentals in winter than in spring (**55% fewer with Poisson, 42% fewer with the negative binomial**) and on holidays compared with regular weekdays (**18% and 23% fewer**, respectively).
    - **Weather.** Both models estimate more rentals as temperatures rise and fewer as rainfall increases. For each additional **1 mm of rain**, Poisson estimates **43% fewer** rentals and the negative binomial estimates **12% fewer**.

    Each comparison holds the other predictors fixed. The models agree on the direction of several effects, but the choice of model matters for how much of a drop planners expect in rain and whether 18:00 is busier than 08:00. -->
    """)


@app.cell
def _(analysis_df, nb_alpha, nb_fit, np, pd, poisson_fit):
    def _():
        ### Compute Pearson residuals for Poisson and Negative Binomial models
        mu_pois = poisson_fit.fittedvalues
        mu_nb = nb_fit.fittedvalues

        # Pearson residual: (y - mu) / sqrt(Var(y))
        # For Poisson: Var(y) = mu
        # For NB (statsmodels family with variance = mu + alpha * mu^2): Var(y) = mu + alpha * mu^2
        resid_df = analysis_df[["hour", "day_type", "temperature", "rainfall", "humidity", "wind", "snowfall"]].copy()
        resid_df["pearson_pois"] = (analysis_df["rentals"] - mu_pois) / np.sqrt(mu_pois)
        resid_df["pearson_nb"] = (analysis_df["rentals"] - mu_nb) / np.sqrt(mu_nb + nb_alpha * (mu_nb**2))

        # Bin continuous weather variables for grouped diagnostics
        resid_df["temp_band"] = pd.cut(
            resid_df["temperature"],
            bins=[-30, 0, 10, 20, 50],
            labels=["<= 0°C", "0–10°C", "10–20°C", "> 20°C"],
        )
        resid_df["rain_band"] = np.where(resid_df["rainfall"] > 0, "Rain (> 0 mm)", "Dry (0 mm)")

        def _summarize_group(group_col):
            grouped = (
                resid_df.groupby(group_col, observed=False)
                .agg(
                    n=("pearson_pois", "size"),
                    pois_mean_resid=("pearson_pois", "mean"),
                    pois_rmse_resid=("pearson_pois", lambda s: float(np.sqrt(np.mean(s**2)))),
                    nb_mean_resid=("pearson_nb", "mean"),
                    nb_rmse_resid=("pearson_nb", lambda s: float(np.sqrt(np.mean(s**2)))),
                )
                .reset_index()
            )
            grouped.insert(0, "dimension", group_col)
            grouped = grouped.rename(columns={group_col: "category"})
            return grouped

        pearson_summary_df = pd.concat(
            [
                _summarize_group("hour"),
                _summarize_group("day_type"),
                _summarize_group("temp_band"),
                _summarize_group("rain_band"),
            ],
            ignore_index=True,
        )
        # return mo.vstack(
        #     [
        #         mo.md("### Pearson Residuals Summary (Mean & RMS Pearson Residual by Subgroup)"),
        #         mo.ui.table(pearson_summary_df.round(3), page_size=15, selection=None),
        #     ]
        # )


    _()


@app.cell
def _(analysis_df, nb_fit, np, pd, poisson_fit):
    # Simulate rental counts for a typical weekday in Spring
    reference_df = pd.DataFrame({
        "hour": np.arange(24),
        "season": "Spring",
        "day_type": "Weekday",
        "temperature": analysis_df["temperature"].median(),
        "humidity": analysis_df["humidity"].median(),
        "wind": analysis_df["wind"].median(),
        "rainfall": analysis_df["rainfall"].median(),
        "snowfall": analysis_df["snowfall"].median(),
    })

    poisson_means = poisson_fit.predict(reference_df)
    nb_means = nb_fit.predict(reference_df)

    alpha = nb_fit.model.family.alpha
    rng = np.random.default_rng(42)

    results = []

    for hour in range(24):

        # Poisson simulation
        p_draws = rng.poisson(
            poisson_means.iloc[hour], size=10000
        )

        # Negative Binomial simulation
        mu = nb_means.iloc[hour]
        size = 1 / alpha
        probability = size / (size + mu)

        nb_draws = rng.negative_binomial(
            size, probability, size=10000
        )

        results.append({
            "Hour": hour,
            "Model": "Poisson",
            "5th percentile (P05)": np.percentile(p_draws, 5),
            "95th percentile (P95)": np.percentile(p_draws, 95),
        })

        results.append({
            "Hour": hour,
            "Model": "Negative binomial",
            "5th percentile (P05)": np.percentile(nb_draws, 5),
            "95th percentile (P95)": np.percentile(nb_draws, 95),
        })

    sim_comparison_df = pd.DataFrame(results)
    return alpha, sim_comparison_df


@app.cell
def _(analysis_df, nb_alpha, nb_fit, np, pd, poisson_fit):
    def _():
        ### Simulate 5th to 95th percentile ranges for a typical hour (Poisson vs. NB)
        rng = np.random.default_rng(42)
        n_draws = 10_000

        # Construct a "typical hour" profile using modal categories and median weather
        typical_hour = int(analysis_df["hour"].mode().iloc[0])
        typical_season = str(analysis_df["season"].mode().iloc[0])
        typical_day_type = str(analysis_df["day_type"].mode().iloc[0])

        typical_profile = pd.DataFrame(
            {
                "hour": [typical_hour],
                "season": [typical_season],
                "day_type": [typical_day_type],
                "temperature": [float(analysis_df["temperature"].median())],
                "humidity": [float(analysis_df["humidity"].median())],
                "wind": [float(analysis_df["wind"].median())],
                "rainfall": [float(analysis_df["rainfall"].median())],
                "snowfall": [float(analysis_df["snowfall"].median())],
            }
        )

        mu_p = float(poisson_fit.predict(typical_profile).iloc[0])
        mu_n = float(nb_fit.predict(typical_profile).iloc[0])

        # Simulate count draws:
        # Poisson: Count ~ Poisson(mu)
        # Gamma-Poisson mixture for NB with Var(Y) = mu + alpha * mu^2:
        # shape k = 1 / alpha, scale theta = alpha * mu, then Y ~ Poisson(Lambda), Lambda ~ Gamma(k, theta)
        sim_pois = rng.poisson(lam=mu_p, size=n_draws)

        shape_k = 1.0 / nb_alpha
        scale_theta = nb_alpha * mu_n
        lam_draws = rng.gamma(shape=shape_k, scale=scale_theta, size=n_draws)
        sim_nb = rng.poisson(lam=lam_draws)

        sim_comparison_df = pd.DataFrame(
            [
                {
                    "Model": "Poisson",
                    "Expected mean": mu_p,
                    "5th percentile (P05)": np.percentile(sim_pois, 5),
                    "Median (P50)": np.percentile(sim_pois, 50),
                    "95th percentile (P95)": np.percentile(sim_pois, 95),
                    "P95 - P05 spread": np.percentile(sim_pois, 95) - np.percentile(sim_pois, 5),
                },
                {
                    "Model": "Negative Binomial",
                    "Expected mean": mu_n,
                    "5th percentile (P05)": np.percentile(sim_nb, 5),
                    "Median (P50)": np.percentile(sim_nb, 50),
                    "95th percentile (P95)": np.percentile(sim_nb, 95),
                    "P95 - P05 spread": np.percentile(sim_nb, 95) - np.percentile(sim_nb, 5),
                },
            ]
        )

        profile_note = (
            f"**Typical hour profile:** hour = `{typical_hour:02d}:00`, "
            f"season = `{typical_season}`, day_type = `{typical_day_type}`, "
            f"median temp = `{typical_profile['temperature'].iloc[0]:.1f}°C`, "
            f"median rain = `{typical_profile['rainfall'].iloc[0]:.1f} mm` (`n = {n_draws:,}` draws)"
        )
        # return mo.vstack(
        #     [
        #         mo.md("### Typical-Hour Simulation (5th–95th Percentile Range)"),
        #         mo.md(profile_note),
        #         mo.ui.table(sim_comparison_df.round(1), selection=None),
        #     ]
        # )


    _()


@app.cell
def _(nb_fit, poisson_fit, sim_comparison_df):

    comparison_df = sim_comparison_df.copy()

    comparison_df["Model"] = (
        comparison_df["Model"].astype(str).str.strip().str.lower()
    )

    poisson_row = comparison_df.loc[
        (comparison_df["Model"] == "poisson")
        & (comparison_df["Hour"] == 8)
    ]

    nb_row = comparison_df.loc[
        (comparison_df["Model"] == "negative binomial")
        & (comparison_df["Hour"] == 8)
    ]

    if poisson_row.empty or nb_row.empty:
        raise ValueError("Missing 08:00 prediction results.")

    p05_pois = poisson_row["5th percentile (P05)"].iloc[0]
    p95_pois = poisson_row["95th percentile (P95)"].iloc[0]

    p05_nb = nb_row["5th percentile (P05)"].iloc[0]
    p95_nb = nb_row["95th percentile (P95)"].iloc[0]

    poisson_ll = poisson_fit.llf
    nb_ll = nb_fit.llf

    poisson_width = p95_pois - p05_pois
    nb_width = p95_nb - p05_nb

    if nb_fit.converged and poisson_fit.converged and nb_ll > poisson_ll:
        recommendation = "Negative Binomial"
        reason = "Higher log-likelihood and successful convergence."
    elif poisson_fit.converged and not nb_fit.converged:
        recommendation = "Poisson"
        reason = "Negative Binomial did not converge."
    elif nb_fit.converged and not poisson_fit.converged:
        recommendation = "Negative Binomial"
        reason = "Only Negative Binomial converged."
    else:
        recommendation = "Further validation required"
        reason = "No clear winner from current diagnostics."

    # mo.md(f"""
    # # Model Recommendation Summary

    # ## Recommended model: {recommendation}

    # **Reason:** {reason}

    # | Metric | Poisson | Negative Binomial |
    # |---|---:|---:|
    # | Log-likelihood | {poisson_ll:.2f} | {nb_ll:.2f} |
    # | Convergence | {poisson_fit.converged} | {nb_fit.converged} |
    # | P05 at 08:00 | {p05_pois:.0f} | {p05_nb:.0f} |
    # | P95 at 08:00 | {p95_pois:.0f} | {p95_nb:.0f} |
    # | Interval width | {poisson_width:.0f} | {nb_width:.0f} |

    # ### Business interpretation

    # The Poisson model assumes variance equals the expected count.

    # The Negative Binomial model allows additional variation:

    # Variance = μ + αμ²

    # Estimated dispersion parameter: **α = {nb_alpha:.4f}**.

    # ### Operational recommendation

    # Use the prediction intervals to understand potential hourly demand,
    # identify uncertain periods and plan appropriate spare-bike capacity.

    # The recommendation is provisional until both models are tested
    # against held-out data.
    # """)


@app.cell
def _(sim_comparison_df):
    sim_comparison_df["Model"].unique()


@app.cell
def _():
    ### Make Altair available across dashboard cells and enable clean styling
    return


@app.cell
def _(analysis_df, mo):
    ### Interactive scenario controls for the live rental simulator (Part C UI)
    hour_slider = mo.ui.slider(
        start=0,
        stop=23,
        step=1,
        value=int(analysis_df["hour"].mode().iloc[0]),
        label="Hour of day",
        show_value=True,
    )
    season_dropdown = mo.ui.dropdown(
        options=["Spring", "Summer", "Autumn", "Winter"],
        value=str(analysis_df["season"].mode().iloc[0]),
        label="Season",
    )
    day_type_dropdown = mo.ui.dropdown(
        options=["Weekday", "Weekend", "Holiday"],
        value=str(analysis_df["day_type"].mode().iloc[0]),
        label="Day type",
    )
    temp_slider = mo.ui.slider(
        start=-15.0,
        stop=40.0,
        step=0.5,
        value=round(float(analysis_df["temperature"].median()), 1),
        label="Temperature (°C)",
        show_value=True,
    )
    humidity_slider = mo.ui.slider(
        start=0,
        stop=100,
        step=5,
        value=int(round(float(analysis_df["humidity"].median()))),
        label="Humidity (%)",
        show_value=True,
    )
    wind_slider = mo.ui.slider(
        start=0.0,
        stop=8.0,
        step=0.2,
        value=round(float(analysis_df["wind"].median()), 1),
        label="Wind speed (m/s)",
        show_value=True,
    )
    rain_slider = mo.ui.slider(
        start=0.0,
        stop=30.0,
        step=0.5,
        value=0.0,
        label="Rainfall (mm)",
        show_value=True,
    )
    snow_slider = mo.ui.slider(
        start=0.0,
        stop=10.0,
        step=0.5,
        value=0.0,
        label="Snowfall (cm)",
        show_value=True,
    )

    scenario_controls = mo.vstack(
        [
            mo.md("### Interactive Demand & Uncertainty Explorer"),
            mo.md("Adjust the time, calendar, and weather conditions below to compare predicted demand and 90% prediction ranges (5th–95th percentile)."),
            mo.hstack([hour_slider, season_dropdown, day_type_dropdown], justify="start", gap=1.5),
            mo.hstack([temp_slider, humidity_slider, wind_slider], justify="start", gap=1.5),
            mo.hstack([rain_slider, snow_slider], justify="start", gap=1.5),
        ]
    )
    return (
        day_type_dropdown,
        hour_slider,
        humidity_slider,
        rain_slider,
        scenario_controls,
        season_dropdown,
        snow_slider,
        temp_slider,
        wind_slider,
    )


@app.cell
def _(
    alt,
    day_type_dropdown,
    hour_slider,
    humidity_slider,
    mo,
    nb_alpha,
    nb_fit,
    np,
    pd,
    poisson_fit,
    rain_slider,
    season_dropdown,
    snow_slider,
    temp_slider,
    wind_slider,
):
    def _():
        ### Compute live predictions, 5th–95th percentile intervals, and distribution chart for user-selected scenario
        rng_ui = np.random.default_rng(123)
        n_sim_ui = 10_000

        scenario_df = pd.DataFrame(
            {
                "hour": [int(hour_slider.value)],
                "season": [str(season_dropdown.value)],
                "day_type": [str(day_type_dropdown.value)],
                "temperature": [float(temp_slider.value)],
                "humidity": [float(humidity_slider.value)],
                "wind": [float(wind_slider.value)],
                "rainfall": [float(rain_slider.value)],
                "snowfall": [float(snow_slider.value)],
            }
        )

        pred_p = float(poisson_fit.predict(scenario_df).iloc[0])
        pred_nb = float(nb_fit.predict(scenario_df).iloc[0])

        draws_p = rng_ui.poisson(lam=pred_p, size=n_sim_ui)
        lam_nb = rng_ui.gamma(shape=1.0 / nb_alpha, scale=nb_alpha * pred_nb, size=n_sim_ui)
        draws_nb = rng_ui.poisson(lam=lam_nb)

        p05_p, p50_p, p95_p = np.percentile(draws_p, [5, 50, 95])
        p05_nb, p50_nb, p95_nb = np.percentile(draws_nb, [5, 50, 95])

        kpi_cards = mo.hstack(
            [
                mo.stat(
                    value=f"{pred_p:,.0f} bikes",
                    label="Poisson Expected Demand",
                    caption=f"90% range: {p05_p:,.0f} – {p95_p:,.0f} (spread: {p95_p - p05_p:,.0f})",
                ),
                mo.stat(
                    value=f"{pred_nb:,.0f} bikes",
                    label="Negative Binomial Expected Demand",
                    caption=f"90% range: {p05_nb:,.0f} – {p95_nb:,.0f} (spread: {p95_nb - p05_nb:,.0f})",
                ),
                mo.stat(
                    value=f"{(p95_nb - p05_nb) / max(p95_p - p05_p, 1.0):.1f}×",
                    label="NB vs. Poisson Interval Width",
                    caption=f"Overdispersion α = {nb_alpha:.4f}",
                ),
            ],
            widths="equal",
            gap=1.0,
        )

        dist_df = pd.concat(
            [
                pd.DataFrame({"Model": "Poisson", "Simulated Rentals": draws_p}),
                pd.DataFrame({"Model": "Negative Binomial", "Simulated Rentals": draws_nb}),
            ],
            ignore_index=True,
        )

        sim_hist_chart = (
            alt.Chart(dist_df)
            .transform_bin("binned_rentals", "Simulated Rentals", bin=alt.Bin(maxbins=45))
            .mark_area(opacity=0.45, interpolate="step")
            .encode(
                x=alt.X("binned_rentals:Q", title="Simulated Hourly Rentals"),
                x2="binned_rentals_end:Q",
                y=alt.Y("count():Q", stack=None, title="Simulation Draws (out of 10,000)"),
                color=alt.Color(
                    "Model:N",
                    scale=alt.Scale(
                        domain=["Poisson", "Negative Binomial"], range=["#4c78a8", "#f58518"]
                    ),
                ),
                tooltip=["Model:N", "count():Q"],
            )
            .properties(
                title=f"Predictive Rental Distribution at {int(hour_slider.value):02d}:00 ({season_dropdown.value}, {day_type_dropdown.value})",
                width="container",
                height=300,
            )
        )
        return


    _()


@app.cell
def _(alpha, analysis_df, nb_fit, np, pd, poisson_fit):
    # Calculate fitted values from both models
    mu_pois = np.maximum(
        np.asarray(poisson_fit.fittedvalues), 1e-8
    )

    mu_nb = np.maximum(
        np.asarray(nb_fit.fittedvalues), 1e-8
    )

    nb_dispersion = nb_fit.model.family.alpha

    # Prepare residual dataset
    resid_data = analysis_df[
        [
            "rentals",
            "hour",
            "day_type",
            "season",
            "temperature",
            "rainfall",
        ]
    ].copy()

    # Poisson Pearson residuals
    resid_data["pois_resid"] = (
        resid_data["rentals"].to_numpy() - mu_pois
    ) / np.sqrt(mu_pois)

    # Negative Binomial Pearson residuals
    resid_data["nb_resid"] = (
        resid_data["rentals"].to_numpy() - mu_nb
    ) / np.sqrt(mu_nb + alpha * mu_nb**2)

    # Create temperature categories
    resid_data["temperature_band"] = pd.cut(
        resid_data["temperature"],
        bins=[-np.inf, 0, 10, 20, 30, np.inf],
        labels=[
            "Below 0°C",
            "0-10°C",
            "10-20°C",
            "20-30°C",
            "Above 30°C",
        ],
    ).astype(str)

    # Create rainfall categories
    resid_data["rainfall_band"] = np.where(
        resid_data["rainfall"].eq(0),
        "No rain",
        "Rain",
    )

    # Dimensions for residual analysis
    dimensions = [
        "hour",
        "day_type",
        "season",
        "temperature_band",
        "rainfall_band",
    ]

    summary_rows = []

    for dimension in dimensions:

        grouped = (
            resid_data.groupby(
                dimension, observed=True
            )
            .agg(
                n=("rentals", "size"),
                pois_rmse_resid=(
                    "pois_resid",
                    lambda x: np.sqrt(np.mean(x**2)),
                ),
                nb_rmse_resid=(
                    "nb_resid",
                    lambda x: np.sqrt(np.mean(x**2)),
                ),
            )
            .reset_index()
        )

        grouped = grouped.rename(
            columns={dimension: "category"}
        )

        grouped["dimension"] = dimension

        summary_rows.append(grouped)

    pearson_summary_df = pd.concat(
        summary_rows,
        ignore_index=True,
    )
    return (pearson_summary_df,)


@app.cell
def _(mo):
    resid_dim_dropdown = mo.ui.dropdown(
        options=[
            "hour",
            "day_type",
            "season",
            "temperature_band",
            "rainfall_band",
        ],
        value="hour",
        label="Select grouping dimension",
    )

    return (resid_dim_dropdown,)


@app.cell
def _():
    # print("Negative Binomial model:", nb_fit is not None)

    # print("Residual columns:")
    # print(pearson_summary_df.columns.tolist())

    # print("\nResidual results:")
    # print(pearson_summary_df[
    #     ["category", "pois_rmse_resid", "nb_rmse_resid"]
    # ].head(10))
    return


@app.cell
def _(alt, pd, pearson_summary_df, resid_dim_dropdown):

    selected_dim = resid_dim_dropdown.value

    sub_resid = pearson_summary_df[
        pearson_summary_df["dimension"] == selected_dim
    ].copy()

    sub_resid["category"] = sub_resid["category"].astype(str)

    resid_long = sub_resid.melt(
        id_vars=["category", "n"],
        value_vars=["pois_rmse_resid", "nb_rmse_resid"],
        var_name="Model",
        value_name="RMS Pearson Residual",
    )

    resid_long["Model"] = resid_long["Model"].map({
        "pois_rmse_resid": "Poisson",
        "nb_rmse_resid": "Negative Binomial",
    })

    # Explicitly set model categories and order
    resid_long["Model"] = pd.Categorical(
        resid_long["Model"],
        categories=["Poisson", "Negative Binomial"],
        ordered=True,
    )

    bars = alt.Chart(resid_long).mark_bar().encode(
        x=alt.X("category:N", title=selected_dim),
        xOffset=alt.XOffset("Model:N"),
        y=alt.Y(
            "RMS Pearson Residual:Q",
            title="RMS Pearson Residual",
        ),
        color=alt.Color(
            "Model:N",
            scale=alt.Scale(
                domain=["Poisson", "Negative Binomial"],
                range=["#4c78a8", "#f58518"],
            ),
        ),
        tooltip=["category", "Model", "RMS Pearson Residual", "n"],
    )

    reference = alt.Chart(
        pd.DataFrame({"target": [1.0]})
    ).mark_rule(
        strokeDash=[5, 5],
        color="black",
    ).encode(y="target:Q")

    resid_chart = (bars + reference).properties(
        title="Poisson vs Negative Binomial: Pearson Residuals",
        height=350,
    )

    # resid_chart
    return (resid_chart,)


@app.cell
def _(analysis_df, mo, nb_alpha, nb_fit, poisson_fit):

    kpi_cards = mo.md(
        f"""
    ## Key Performance Indicators

    | KPI | Result |
    |---|---:|
    | Total operating observations | {len(analysis_df):,} |
    | Average hourly rentals | {analysis_df["rentals"].mean():.1f} |
    | Poisson model converged | {"Yes" if poisson_fit.converged else "No"} |
    | Negative Binomial converged | {"Yes" if nb_fit.converged else "No"} |
    | Estimated NB dispersion (alpha) | {nb_alpha:.4f} |
    | Poisson log-likelihood | {poisson_fit.llf:.2f} |
    | Negative Binomial log-likelihood | {nb_fit.llf:.2f} |
    """
    )

    # kpi_cards
    return (kpi_cards,)


@app.cell
def _(analysis_df, mo):

    season_control = mo.ui.dropdown(
        options=["Spring", "Summer", "Autumn", "Winter"],
        value="Spring",
        label="Select Season"
    )

    day_control = mo.ui.dropdown(
        options=["Weekday", "Weekend", "Holiday"],
        value="Weekday",
        label="Select Day Type"
    )

    temperature_control = mo.ui.slider(
        start=float(analysis_df["temperature"].min()),
        stop=float(analysis_df["temperature"].max()),
        value=float(analysis_df["temperature"].median()),
        step=0.5,
        label="Temperature (°C)"
    )

    humidity_control = mo.ui.slider(
        start=0,
        stop=100,
        value=int(analysis_df["humidity"].median()),
        label="Humidity (%)"
    )

    wind_control = mo.ui.slider(
        start=0,
        stop=10,
        value=float(analysis_df["wind"].median()),
        step=0.1,
        label="Wind speed (m/s)"
    )

    rainfall_control = mo.ui.slider(
        start=0,
        stop=max(35, float(analysis_df["rainfall"].max())),
        value=float(analysis_df["rainfall"].median()),
        step=0.5,
        label="Rainfall (mm)"
    )

    snowfall_control = mo.ui.slider(
        start=0,
        stop=max(9, float(analysis_df["snowfall"].max())),
        value=float(analysis_df["snowfall"].median()),
        step=0.1,
        label="Snowfall (cm)"
    )
    return (
        day_control,
        humidity_control,
        rainfall_control,
        season_control,
        snowfall_control,
        temperature_control,
        wind_control,
    )


@app.cell
def _(
    alt,
    day_control,
    humidity_control,
    nb_fit,
    np,
    pd,
    poisson_fit,
    rainfall_control,
    season_control,
    snowfall_control,
    temperature_control,
    wind_control,
):

    dashboard_scenario_df = pd.DataFrame({
        "hour": np.arange(24),
        "season": season_control.value,
        "day_type": day_control.value,
        "temperature": temperature_control.value,
        "humidity": humidity_control.value,
        "wind": wind_control.value,
        "rainfall": rainfall_control.value,
        "snowfall": snowfall_control.value
    })

    dashboard_scenario_df["Poisson"] = poisson_fit.predict(
        dashboard_scenario_df
    )

    dashboard_scenario_df["Negative Binomial"] = nb_fit.predict(
        dashboard_scenario_df
    )

    sim_hist_chart = (
        alt.Chart(
            dashboard_scenario_df.melt(
                id_vars=["hour"],
                value_vars=["Poisson", "Negative Binomial"],
                var_name="Model",
                value_name="Predicted rentals"
            )
        )
        .mark_line(point=True, strokeWidth=2)
        .encode(
            x=alt.X("hour:Q", title="Hour of day"),
            y=alt.Y("Predicted rentals:Q", title="Predicted rentals"),
            color=alt.Color("Model:N"),
            tooltip=["hour", "Model", "Predicted rentals"]
        )
        .properties(
            title="Hourly Bike Rental Predictions",
            height=320
        )
    )

    # sim_hist_chart
    return dashboard_scenario_df, sim_hist_chart


@app.cell
def _(alt, effects_df):

    effects_long_dashboard = effects_df.melt(
        id_vars=["Comparison"],
        value_vars=[
            "Poisson change (%)",
            "Negative binomial change (%)"
        ],
        var_name="Model",
        value_name="Percentage change"
    )

    effects_long_dashboard["Model"] = (
        effects_long_dashboard["Model"].map({
            "Poisson change (%)": "Poisson",
            "Negative binomial change (%)": "Negative Binomial"
        })
    )

    multipliers_chart = (
        alt.Chart(effects_long_dashboard)
        .mark_bar()
        .encode(
            y=alt.Y(
                "Comparison:N",
                sort="-x",
                title="Rental drivers"
            ),
            x=alt.X(
                "Percentage change:Q",
                title="Change in rentals (%)"
            ),
            color=alt.Color("Model:N"),
            yOffset="Model:N",
            tooltip=[
                "Comparison",
                "Model",
                alt.Tooltip("Percentage change:Q", format=".2f")
            ]
        )
        .properties(
            title="Factors Affecting Bike Rental Demand",
            height=550
        )
    )

    # multipliers_chart
    return (multipliers_chart,)


@app.cell
def _(
    dashboard_scenario_df,
    effects_df,
    kpi_cards,
    mo,
    multipliers_chart,
    pearson_summary_df,
    resid_chart,
    resid_dim_dropdown,
    scenario_controls,
    sim_hist_chart,
):

    overview_tab = mo.vstack([
        mo.md("# Seoul Shared Bikes Dashboard"),
        mo.md("### Demand and Uncertainty Simulator"),
        scenario_controls,
        kpi_cards,
        sim_hist_chart,
        mo.md("### Hourly Prediction Comparison"),
        mo.ui.table(
            dashboard_scenario_df.round(1),
            selection=None
        )
    ], gap=1)

    drivers_tab = mo.vstack([
        mo.md("## Rental Drivers and Multiplicative Effects"),
        mo.md(
            "Compare how time, weather, season and day type "
            "influence bike rental demand."
        ),
        multipliers_chart,
        mo.md("### Complete Coefficient Table"),
        mo.ui.table(
            effects_df.round(2),
            page_size=12,
            selection=None
        )
    ], gap=1)

    diagnostics_tab = mo.vstack([
        mo.md("## Residual and Dispersion Diagnostics"),
        mo.md(
            "Compare the Pearson residuals of both models. "
            "An RMS value around 1 is a useful reference."
        ),
        resid_dim_dropdown,
        resid_chart,
        mo.ui.table(
            pearson_summary_df.round(3),
            page_size=12,
            selection=None
        )
    ], gap=1)

    dashboard_tabs = mo.ui.tabs({
        "1. Demand & Uncertainty": overview_tab,
        "2. Rental Drivers": drivers_tab,
        "3. Residual Diagnostics": diagnostics_tab
    })

    dashboard_tabs


if __name__ == "__main__":
    app.run()
