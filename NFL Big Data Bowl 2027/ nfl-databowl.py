# %% [code] {"jupyter":{"outputs_hidden":false}}
# This Python 3 environment comes with many helpful analytics libraries installed
# It is defined by the kaggle/python Docker image: https://github.com/kaggle/docker-python
# For example, here's several helpful packages to load

import numpy as np # linear algebra
import pandas as pd # data processing, CSV file I/O (e.g. pd.read_csv)

# Input data files are available in the read-only "../input/" directory
# For example, running this (by clicking run or pressing Shift+Enter) will list all files under the input directory

import os
for dirname, _, filenames in os.walk('/kaggle/input'):
    for filename in filenames:
        print(os.path.join(dirname, filename))

# You can write up to 20GB to the current directory (/kaggle/working/) that gets preserved as output when you create a version using "Save & Run All" 
# You can also write temporary files to /kaggle/temp/, but they won't be saved outside of the current session

# Use the kagglehub client library to attach Kaggle resources like competitions, datasets, and models to your session
# Learn more about kagglehub: https://github.com/Kaggle/kagglehub/blob/main/README.md

import kagglehub
# kagglehub.dataset_download('<owner>/<dataset-slug>')

# %% [code] {"execution":{"iopub.status.busy":"2026-12-21T00:57:17.062856Z","iopub.execute_input":"2026-12-21T00:57:17.063271Z","iopub.status.idle":"2026-12-21T00:57:23.063077Z","shell.execute_reply.started":"2026-12-21T00:57:17.063230Z","shell.execute_reply":"2026-12-21T00:57:23.061611Z"}}
# Cell 1: Imports and paths

import glob, os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.formula.api as smf

pd.set_option("display.max_columns", 50)

# Find the competition folder automatically
DATA = os.path.dirname(glob.glob("/kaggle/input/**/players.csv", recursive=True)[0])
print(DATA)
print(os.listdir(DATA))

# %% [code] {"execution":{"iopub.status.busy":"2026-12-21T00:57:53.504334Z","iopub.execute_input":"2026-12-21T00:57:53.505844Z","iopub.status.idle":"2026-12-21T00:57:53.758372Z","shell.execute_reply.started":"2026-12-21T00:57:53.505799Z","shell.execute_reply":"2026-12-21T00:57:53.756808Z"}}
# Cell 2: Load the small tables

players  = pd.read_csv(f"{DATA}/players.csv")
combine  = pd.read_csv(f"{DATA}/combine_results.csv")
games    = pd.read_csv(f"{DATA}/games.csv")
career   = pd.read_csv(f"{DATA}/player_career_successes.csv")

# Group positions into simple buckets
pos_map = {
    "WR":"WR","TE":"TE","RB":"RB","FB":"RB",
    "CB":"DB","SS":"DB","FS":"DB","DB":"DB",
    "T":"OL","G":"OL","C":"OL",
    "DE":"DL","DT":"DL","NT":"DL",
    "OLB":"LB","ILB":"LB","MLB":"LB",
}
players["pos_group"] = players["nfl_position"].map(pos_map)
print(players["pos_group"].value_counts())

# %% [code] {"execution":{"iopub.status.busy":"2026-12-21T00:58:07.503907Z","iopub.execute_input":"2026-12-21T00:58:07.504285Z","iopub.status.idle":"2026-12-21T00:58:15.238446Z","shell.execute_reply.started":"2026-12-21T00:58:07.504259Z","shell.execute_reply":"2026-12-21T00:58:15.236548Z"}}
# Cell 3: Load only the 40-yard dash tracking (saves memory)

ct = pd.read_csv(
    f"{DATA}/combine_tracking.csv",
    usecols=["nfl_id","event_id","entity_type","time","drill_type","attempt","x","y","s","dis"],
)
dash = ct[(ct.drill_type == "FORTY_YARD_DASH") & (ct.entity_type == "PLAYER")].copy()
dash["time"] = pd.to_datetime(dash["time"])
print(dash.shape, dash.event_id.nunique(), "dash attempts")
dash.head()

# %% [code] {"execution":{"iopub.status.busy":"2026-12-21T00:58:24.704011Z","iopub.execute_input":"2026-12-21T00:58:24.704520Z","iopub.status.idle":"2026-12-21T00:58:27.579493Z","shell.execute_reply.started":"2026-12-21T00:58:24.704490Z","shell.execute_reply":"2026-12-21T00:58:27.578294Z"}}
# Cell 4: Turn each dash into features

def dash_features(g):
    g = g.sort_values("time").reset_index(drop=True)
    moving = np.where(g["s"].values >= 1.0)[0]
    if len(moving) == 0:
        return None
    start = max(moving[0] - 1, 0)
    g = g.iloc[start:].copy()
    g["t"] = (g["time"] - g["time"].iloc[0]).dt.total_seconds()
    g["dist"] = g["dis"].fillna(0).cumsum()
    g = g[g["dist"] <= 40]
    if len(g) < 20:
        return None

    top_i = g["s"].idxmax()
    return pd.Series({
        "top_speed":       g["s"].max(),
        "time_to_top":     g.loc[top_i, "t"],
        "speed_at_1s":     np.interp(1.0, g["t"], g["s"]),   # early burst
        "dist_at_2s":      np.interp(2.0, g["t"], g["dist"]),
        "late_speed":      g.loc[g["dist"] >= 30, "s"].mean(),  # yards 30-40
    })

feats = (dash.groupby(["nfl_id","event_id"])
             .apply(dash_features, include_groups=False)
             .dropna()
             .reset_index())

# Keep each player's best (fastest top speed) attempt
feats = feats.sort_values("top_speed", ascending=False).drop_duplicates("nfl_id")
feats["speed_retention"] = feats["late_speed"] / feats["top_speed"]
print(len(feats), "players with dash features")
feats.describe().T

# %% [code] {"execution":{"iopub.status.busy":"2026-12-21T00:58:52.074969Z","iopub.execute_input":"2026-12-21T00:58:52.075428Z","iopub.status.idle":"2026-12-21T01:01:35.255331Z","shell.execute_reply.started":"2026-12-21T00:58:52.075395Z","shell.execute_reply":"2026-12-21T01:01:35.254254Z"}}
# Cell 5: Build NFL in-game speed (read big files in chunks)

reg_games = set(games.loc[games.season_type == "REG", "game_id"])
parts = []

for year in [2023, 2024, 2025]:
    path = f"{DATA}/game_tracking_{year}.csv"
    for chunk in pd.read_csv(path, usecols=["game_id","nfl_id","s"], chunksize=2_000_000):
        chunk = chunk[chunk.game_id.isin(reg_games)]
        chunk["fast"] = (chunk["s"] >= 8).astype(int)   # 8+ yd/s = a real sprint
        parts.append(chunk.groupby("nfl_id").agg(
            game_max_speed=("s","max"),
            frames=("s","size"),
            fast_frames=("fast","sum"),
        ))
    print(year, "done")

game = (pd.concat(parts).groupby("nfl_id")
          .agg(game_max_speed=("game_max_speed","max"),
               frames=("frames","sum"),
               fast_frames=("fast_frames","sum")))
game["sprint_share"] = game["fast_frames"] / game["frames"]   # robust to outliers
game = game.reset_index()
game.describe().T

# %% [code] {"execution":{"iopub.status.busy":"2026-12-21T01:01:47.007414Z","iopub.execute_input":"2026-12-21T01:01:47.007891Z","iopub.status.idle":"2026-12-21T01:01:47.071768Z","shell.execute_reply.started":"2026-12-21T01:01:47.007856Z","shell.execute_reply":"2026-12-21T01:01:47.070663Z"}}
# Cell 6: Merge everything

df = (players[["nfl_id","display_name","pos_group","draft_round"]]
        .merge(combine[["nfl_id","forty","ten_yd_split","combine_weight"]], on="nfl_id")
        .merge(feats.drop(columns="event_id"), on="nfl_id")
        .merge(game, on="nfl_id")
        .merge(career[["nfl_id","career_games_active"]], on="nfl_id"))

# Only keep players with enough NFL snaps so speeds are meaningful
df = df[df.frames >= 3000].dropna(subset=["forty","top_speed","game_max_speed"])
print(df.shape)
df.head()

# %% [code] {"execution":{"iopub.status.busy":"2026-12-21T01:02:01.099506Z","iopub.execute_input":"2026-12-21T01:02:01.100574Z","iopub.status.idle":"2026-12-21T01:02:01.565954Z","shell.execute_reply.started":"2026-12-21T01:02:01.100537Z","shell.execute_reply":"2026-12-21T01:02:01.564487Z"}}
# Cell 7: Does the sensor top speed match NFL game speed?

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
axes[0].scatter(df.forty, df.game_max_speed, alpha=.5)
axes[0].set(xlabel="Official 40 time (s)", ylabel="Max NFL game speed (yd/s)", title="Stopwatch")
axes[1].scatter(df.top_speed, df.game_max_speed, alpha=.5, color="tab:orange")
axes[1].set(xlabel="Sensor top speed in 40 (yd/s)", title="Tracking")
plt.tight_layout(); plt.show()

print(df[["forty","top_speed","speed_at_1s","speed_retention","game_max_speed","sprint_share"]]
        .corr(method="spearman").round(2)[["game_max_speed","sprint_share"]])

# %% [code] {"execution":{"iopub.status.busy":"2026-12-21T01:02:14.280636Z","iopub.execute_input":"2026-12-21T01:02:14.281980Z","iopub.status.idle":"2026-12-21T01:02:14.399276Z","shell.execute_reply.started":"2026-12-21T01:02:14.281946Z","shell.execute_reply":"2026-12-21T01:02:14.397682Z"}}
# Cell 8: Does tracking add value beyond the 40 time? (core result)

d = df.copy()
for c in ["forty","top_speed","speed_at_1s","speed_retention","combine_weight"]:
    d[c] = (d[c] - d[c].mean()) / d[c].std()      # z-scores so effects are comparable

m1 = smf.ols("sprint_share ~ forty + combine_weight + C(pos_group)", d).fit(cov_type="HC3")
m2 = smf.ols("sprint_share ~ forty + top_speed + speed_at_1s + speed_retention "
             "+ combine_weight + C(pos_group)", d).fit(cov_type="HC3")

print("R² stopwatch only:   ", round(m1.rsquared, 3))
print("R² stopwatch+sensor: ", round(m2.rsquared, 3))
print(m2.summary().tables[1])

# %% [code] {"execution":{"iopub.status.busy":"2026-12-21T01:02:28.036457Z","iopub.execute_input":"2026-12-21T01:02:28.037096Z","iopub.status.idle":"2026-12-21T01:02:28.057241Z","shell.execute_reply.started":"2026-12-21T01:02:28.037066Z","shell.execute_reply":"2026-12-21T01:02:28.055943Z"}}
# Cell 9: One clean chart per position group

for pg in ["WR","DB","RB","DL","OL","LB","TE"]:
    s = df[df.pos_group == pg]
    if len(s) >= 15:
        r = s[["speed_retention","sprint_share"]].corr(method="spearman").iloc[0,1]
        print(f"{pg:3s} n={len(s):3d}  retention vs sprint_share  rho={r:.2f}")