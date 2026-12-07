# =============================================================================
# 0. IMPORTS AND SETUP
# =============================================================================
import os
import numpy as np                      # numerical arrays
import pandas as pd                     # DataFrames
import matplotlib.pyplot as plt         # core plotting library
import seaborn as sns                   # statistical plots built on matplotlib
from matplotlib.animation import FuncAnimation   # for animation (section M12)

os.makedirs("plots", exist_ok=True)     # folder where figures are saved
rng = np.random.default_rng(42)         # reproducible random numbers


def finish(fig, name):
    """Helper: tidy layout, save the figure as PNG, then display it."""
    fig.tight_layout()                                      # avoid overlapping labels
    fig.savefig(f"plots/{name}.png", dpi=150, bbox_inches="tight")  # save to disk
    plt.show()                                              # display window / notebook
    plt.close(fig)                                          # free memory


# Sample datasets that ship with seaborn (downloaded on first use, needs internet)
tips = sns.load_dataset("tips")         # restaurant bills and tips
flights = sns.load_dataset("flights")   # monthly airline passengers 1949-1960

print(tips.head())                      # preview first 5 rows
print(tips.describe())                  # summary statistics of numeric columns

# =============================================================================
# PART 1: MATPLOTLIB
# =============================================================================

# -----------------------------------------------------------------------------
# M1. CORE CONCEPT: Figure (canvas) and Axes (one plot area)
# -----------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(8, 5))  # create Figure + one Axes, size in inches
ax.plot([1, 2, 3], [4, 5, 6])           # draw a simple line
ax.set_title("My First Plot")           # title above the plot
ax.set_xlabel("X")                      # x-axis label
ax.set_ylabel("Y")                      # y-axis label
finish(fig, "m01_basic")

# -----------------------------------------------------------------------------
# M2. LINE PLOT
# -----------------------------------------------------------------------------
x = np.linspace(0, 10, 100)             # 100 evenly spaced points from 0 to 10

fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(x, np.sin(x), color="royalblue", linestyle="-", linewidth=2,
        label="sin(x)")                 # solid blue line with legend label
ax.plot(x, np.cos(x), color="crimson", linestyle="--", linewidth=2,
        marker="o", markevery=10, markersize=5,
        label="cos(x)")                 # dashed red line with markers every 10th point
ax.set(title="Sine and Cosine", xlabel="x", ylabel="y")  # set several labels at once
ax.legend()                             # show legend using the label= values
ax.grid(alpha=0.3)                      # light grid
finish(fig, "m02_line")

# -----------------------------------------------------------------------------
# M3. SCATTER PLOT
# -----------------------------------------------------------------------------
sx = rng.normal(size=200)               # random x values
sy = 2 * sx + rng.normal(size=200)      # y correlated with x plus noise
sizes = rng.uniform(20, 200, 200)       # per-point marker sizes

fig, ax = plt.subplots(figsize=(7, 5))
sc = ax.scatter(sx, sy, s=sizes,        # s = marker size
                c=sy, cmap="viridis",   # c = color values mapped via colormap
                alpha=0.7, edgecolor="k")  # alpha = transparency, black outline
fig.colorbar(sc, ax=ax, label="y value")   # colorbar legend for the colormap
ax.set(title="Scatter plot", xlabel="x", ylabel="y")
finish(fig, "m03_scatter")

# -----------------------------------------------------------------------------
# M4. BAR CHARTS (simple, horizontal, grouped)
# -----------------------------------------------------------------------------
cats = ["A", "B", "C", "D"]
vals = [23, 45, 12, 36]

fig, axes = plt.subplots(1, 3, figsize=(15, 4))

bars = axes[0].bar(cats, vals, color="steelblue")   # vertical bars
axes[0].bar_label(bars)                             # write value on top of each bar
axes[0].set_title("Bar")

axes[1].barh(cats, vals, color="seagreen")          # horizontal bars
axes[1].set_title("Horizontal bar")

pos = np.arange(len(cats))                          # numeric x positions 0..3
w = 0.35                                            # bar width
axes[2].bar(pos - w / 2, [20, 35, 30, 35], w, label="2025")  # left bar of each pair
axes[2].bar(pos + w / 2, [25, 32, 34, 20], w, label="2026")  # right bar of each pair
axes[2].set_xticks(pos, cats)                       # put category names on ticks
axes[2].set_title("Grouped bar")
axes[2].legend()
finish(fig, "m04_bars")

# -----------------------------------------------------------------------------
# M5. HISTOGRAM
# -----------------------------------------------------------------------------
data = rng.normal(50, 10, 1000)         # 1000 samples, mean 50, std 10

fig, ax = plt.subplots(figsize=(7, 5))
ax.hist(data, bins=30, color="teal", edgecolor="white")  # bins = number of bars
ax.axvline(data.mean(), color="red", linestyle="--", label="Mean")  # vertical line at mean
ax.set(title="Histogram", xlabel="value", ylabel="count")
ax.legend()
finish(fig, "m05_hist")

# -----------------------------------------------------------------------------
# M6. BOX PLOT, PIE CHART, AREA PLOT (side by side)
# -----------------------------------------------------------------------------
groups = [rng.normal(m, 1, 100) for m in (0, 1, 2)]  # three samples with different means

fig, axes = plt.subplots(1, 3, figsize=(14, 4))

axes[0].boxplot(groups)                              # box plot of 3 groups
axes[0].set_xticks([1, 2, 3], ["G1", "G2", "G3"])    # name the groups
axes[0].set_title("Box plot")

axes[1].pie([30, 25, 45], labels=["X", "Y", "Z"],
            autopct="%1.1f%%",                       # show percentages
            startangle=90)                           # rotate start of first slice
axes[1].set_title("Pie chart")

ax_x = np.arange(10)
axes[2].fill_between(ax_x, ax_x ** 1.5, alpha=0.4)   # shaded area under the curve
axes[2].plot(ax_x, ax_x ** 1.5)                      # line on top of the area
axes[2].set_title("Area plot")
finish(fig, "m06_box_pie_area")

# -----------------------------------------------------------------------------
# M7. SUBPLOTS AND LAYOUTS
# -----------------------------------------------------------------------------
fig, axes = plt.subplots(2, 2, figsize=(10, 8), sharex=True)  # 2x2 grid, shared x-axis
axes[0, 0].plot(x, np.sin(x));  axes[0, 0].set_title("sin")
axes[0, 1].plot(x, np.cos(x));  axes[0, 1].set_title("cos")
axes[1, 0].plot(x, x ** 2);     axes[1, 0].set_title("square")
axes[1, 1].plot(x, np.sqrt(x)); axes[1, 1].set_title("sqrt")
fig.suptitle("2x2 Grid", fontsize=16)                # overall title
finish(fig, "m07_subplots")

# Unequal layout with subplot_mosaic: each string is a named axes
fig, axd = plt.subplot_mosaic([["top", "top"], ["left", "right"]], figsize=(8, 6))
axd["top"].plot(x, np.sin(x))
axd["left"].hist(data)
axd["right"].scatter(x, np.cos(x))
finish(fig, "m07_mosaic")

# -----------------------------------------------------------------------------
# M8. CUSTOMIZATION: limits, ticks, spines, annotations, reference lines
# -----------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(x, np.sin(x))

ax.set_xlim(0, 10)                                   # x-axis range
ax.set_ylim(-1.5, 1.5)                               # y-axis range
ax.set_xticks([0, 2.5, 5, 7.5, 10])                  # custom tick positions
ax.tick_params(axis="both", labelsize=12)            # tick label font size
ax.spines[["top", "right"]].set_visible(False)       # remove top and right borders

ax.annotate("Peak", xy=(np.pi / 2, 1), xytext=(3, 1.2),
            arrowprops=dict(arrowstyle="->"))        # text with an arrow
ax.text(8, -1.2, "Note here", fontsize=10, style="italic")  # free text at (x, y)
ax.axhline(0, color="gray", linewidth=0.8)           # horizontal reference line
ax.axvspan(2, 4, color="yellow", alpha=0.2)          # highlighted vertical band
finish(fig, "m08_customize")

# Twin y-axis and log scale
fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(x, np.exp(x / 3), color="tab:blue")
ax.set_yscale("log")                                 # logarithmic y-axis
ax.set_ylabel("exp (log scale)", color="tab:blue")
ax2 = ax.twinx()                                     # second y-axis sharing x
ax2.plot(x, np.sin(x), color="tab:orange")
ax2.set_ylabel("sin", color="tab:orange")
finish(fig, "m08_twin_log")

# -----------------------------------------------------------------------------
# M9. STYLES AND GLOBAL SETTINGS
# -----------------------------------------------------------------------------
print(plt.style.available)                           # list all built-in styles
plt.style.use("ggplot")                              # apply a style globally
plt.rcParams.update({                                # change default settings
    "figure.figsize": (8, 5),
    "font.size": 12,
    "axes.titlesize": 14,
    "axes.grid": True,
})
fig, ax = plt.subplots()
ax.plot(x, np.sin(x))
ax.set_title("ggplot style")
finish(fig, "m09_style")
plt.style.use("default")                             # reset to default style

# -----------------------------------------------------------------------------
# M10. SAVING FIGURES (formats and options)
# -----------------------------------------------------------------------------
fig, ax = plt.subplots()
ax.plot(x, np.sin(x))
fig.savefig("plots/m10_hires.png", dpi=300, bbox_inches="tight")  # high-res raster
fig.savefig("plots/m10_vector.pdf")                  # vector format for papers
fig.savefig("plots/m10_vector.svg")                  # vector format for web
plt.close(fig)

# -----------------------------------------------------------------------------
# M11. IMAGES / HEATMAPS, CONTOURS, 3D SURFACE
# -----------------------------------------------------------------------------
matrix = rng.random((10, 10))
X, Y = np.meshgrid(np.linspace(-3, 3, 100), np.linspace(-3, 3, 100))  # 2D grid
Z = np.exp(-(X ** 2 + Y ** 2))                       # Gaussian bump

fig = plt.figure(figsize=(15, 4.5))

ax1 = fig.add_subplot(1, 3, 1)
im = ax1.imshow(matrix, cmap="coolwarm")             # matrix as colored image
fig.colorbar(im, ax=ax1)
ax1.set_title("imshow")

ax2 = fig.add_subplot(1, 3, 2)
cf = ax2.contourf(X, Y, Z, levels=20, cmap="viridis")  # filled contour plot
fig.colorbar(cf, ax=ax2)
ax2.set_title("contourf")

ax3 = fig.add_subplot(1, 3, 3, projection="3d")      # 3D axes
ax3.plot_surface(X, Y, Z, cmap="viridis")            # 3D surface
ax3.set_title("3D surface")
finish(fig, "m11_image_contour_3d")

# -----------------------------------------------------------------------------
# M12. ANIMATION (saved as GIF; requires pillow: pip install pillow)
# -----------------------------------------------------------------------------
fig, ax = plt.subplots()
line, = ax.plot([], [])                              # empty line to update each frame
ax.set(xlim=(0, 10), ylim=(-1.5, 1.5))


def update(frame):
    line.set_data(x, np.sin(x + frame / 10))         # shift the sine wave per frame
    return (line,)


ani = FuncAnimation(fig, update, frames=60, interval=50)  # 60 frames, 50 ms each
ani.save("plots/m12_wave.gif", writer="pillow")      # write animation to disk
plt.close(fig)

# =============================================================================
# PART 2: SEABORN
# =============================================================================

# -----------------------------------------------------------------------------
# S1. THEMES
# -----------------------------------------------------------------------------
sns.set_theme(style="whitegrid",                     # darkgrid, whitegrid, dark, white, ticks
              palette="deep",                        # default color palette
              context="notebook",                    # paper, notebook, talk, poster (scales sizes)
              font_scale=1.1)                        # multiply all font sizes

# -----------------------------------------------------------------------------
# S2. RELATIONAL PLOTS (scatter, line)
# -----------------------------------------------------------------------------
# Axes-level: draws on one matplotlib Axes, accepts ax=
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
sns.scatterplot(data=tips, x="total_bill", y="tip",
                hue="day",                           # color by category
                size="size",                         # marker size by column
                style="time",                        # marker shape by category
                ax=axes[0])
sns.lineplot(data=flights, x="year", y="passengers",
             hue="month", ax=axes[1])                # one line per month
axes[0].set_title("scatterplot")
axes[1].set_title("lineplot")
finish(fig, "s02_relational")

# Figure-level: creates its own figure and facets into rows/columns
g = sns.relplot(data=tips, x="total_bill", y="tip",
                hue="smoker", col="time", row="sex",  # split into a grid of subplots
                kind="scatter", height=3.5)
g.savefig("plots/s02_relplot.png", dpi=150)
plt.show()

# -----------------------------------------------------------------------------
# S3. DISTRIBUTION PLOTS
# -----------------------------------------------------------------------------
fig, axes = plt.subplots(2, 3, figsize=(16, 9))
sns.histplot(data=tips, x="total_bill", bins=25, kde=True,
             hue="sex", multiple="stack", ax=axes[0, 0])   # stacked hist + density curve
axes[0, 0].set_title("histplot")
sns.kdeplot(data=tips, x="total_bill", hue="day",
            fill=True, common_norm=False, ax=axes[0, 1])   # smooth density per group
axes[0, 1].set_title("kdeplot")
sns.ecdfplot(data=tips, x="total_bill", ax=axes[0, 2])     # empirical cumulative distribution
axes[0, 2].set_title("ecdfplot")
sns.rugplot(data=tips, x="total_bill", ax=axes[1, 0])      # tick marks for every observation
axes[1, 0].set_title("rugplot")
sns.histplot(data=tips, x="total_bill", y="tip",
             cbar=True, ax=axes[1, 1])                     # 2D histogram
axes[1, 1].set_title("2D histplot")
sns.kdeplot(data=tips, x="total_bill", y="tip",
            fill=True, ax=axes[1, 2])                      # 2D density
axes[1, 2].set_title("2D kdeplot")
finish(fig, "s03_distributions")

# Figure-level distribution plot faceted by column
g = sns.displot(data=tips, x="total_bill", col="time", kind="hist", kde=True)
g.savefig("plots/s03_displot.png", dpi=150)
plt.show()

# -----------------------------------------------------------------------------
# S4. CATEGORICAL PLOTS
# -----------------------------------------------------------------------------
fig, axes = plt.subplots(2, 4, figsize=(20, 9))
sns.countplot(data=tips, x="day", hue="sex", ax=axes[0, 0])           # count of rows per category
axes[0, 0].set_title("countplot")
sns.barplot(data=tips, x="day", y="total_bill",
            errorbar="sd", ax=axes[0, 1])                             # mean with std-dev bars
axes[0, 1].set_title("barplot (mean ± sd)")
sns.boxplot(data=tips, x="day", y="total_bill",
            hue="smoker", ax=axes[0, 2])                              # quartiles and outliers
axes[0, 2].set_title("boxplot")
sns.violinplot(data=tips, x="day", y="total_bill",
               hue="sex", split=True, ax=axes[0, 3])                  # density shape, split by hue
axes[0, 3].set_title("violinplot")
sns.stripplot(data=tips, x="day", y="total_bill",
              jitter=True, ax=axes[1, 0])                             # raw points with jitter
axes[1, 0].set_title("stripplot")
sns.swarmplot(data=tips, x="day", y="total_bill",
              size=3, ax=axes[1, 1])                                  # non-overlapping raw points
axes[1, 1].set_title("swarmplot")
sns.pointplot(data=tips, x="day", y="tip",
              hue="sex", ax=axes[1, 2])                               # means connected by lines
axes[1, 2].set_title("pointplot")
sns.violinplot(data=tips, x="day", y="total_bill",
               inner=None, color="lightgray", ax=axes[1, 3])          # violin + points combo
sns.swarmplot(data=tips, x="day", y="total_bill",
              size=2.5, color="k", ax=axes[1, 3])
axes[1, 3].set_title("violin + swarm")
finish(fig, "s04_categorical")

# Figure-level categorical plot faceted by column
g = sns.catplot(data=tips, x="day", y="total_bill", kind="box", col="time")
g.savefig("plots/s04_catplot.png", dpi=150)
plt.show()

# -----------------------------------------------------------------------------
# S5. REGRESSION PLOTS
# -----------------------------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(16, 5))
sns.regplot(data=tips, x="total_bill", y="tip", ax=axes[0])           # linear fit + confidence band
axes[0].set_title("regplot")
sns.regplot(data=tips, x="total_bill", y="tip",
            order=2, ax=axes[1])                                      # polynomial fit (degree 2)
axes[1].set_title("regplot order=2")
sns.residplot(data=tips, x="total_bill", y="tip", ax=axes[2])         # residuals of linear fit
axes[2].set_title("residplot")
finish(fig, "s05_regression")

# Figure-level: regression split by hue and facets
g = sns.lmplot(data=tips, x="total_bill", y="tip", hue="smoker", col="time")
g.savefig("plots/s05_lmplot.png", dpi=150)
plt.show()

# -----------------------------------------------------------------------------
# S6. HEATMAPS AND CORRELATION
# -----------------------------------------------------------------------------
corr = tips.select_dtypes("number").corr()                            # correlation matrix
pivot = flights.pivot(index="month", columns="year", values="passengers")  # month x year table

fig, axes = plt.subplots(1, 2, figsize=(16, 6))
sns.heatmap(corr, annot=True, fmt=".2f",                              # write values in cells
            cmap="coolwarm", vmin=-1, vmax=1,                         # fixed color range
            linewidths=0.5, square=True, ax=axes[0])
axes[0].set_title("Correlation heatmap")
sns.heatmap(pivot, cmap="YlGnBu", annot=True, fmt="d",
            ax=axes[1])
axes[1].set_title("Passengers: month x year")
finish(fig, "s06_heatmaps")

g = sns.clustermap(pivot, cmap="viridis", standard_scale=1)           # rows/cols clustered
g.savefig("plots/s06_clustermap.png", dpi=150)
plt.show()

# -----------------------------------------------------------------------------
# S7. MULTI-VARIABLE PLOTS (pairplot and jointplot)
# -----------------------------------------------------------------------------
g = sns.pairplot(tips, hue="sex",                                     # all numeric pairs
                 diag_kind="kde", corner=True)                        # kde on diagonal, lower triangle only
g.savefig("plots/s07_pairplot.png", dpi=120)
plt.show()

g = sns.jointplot(data=tips, x="total_bill", y="tip",
                  kind="reg")                                         # scatter, kde, hist, hex, reg
g.savefig("plots/s07_jointplot.png", dpi=150)
plt.show()

# -----------------------------------------------------------------------------
# S8. FACETGRID (custom faceting with any plotting function)
# -----------------------------------------------------------------------------
g = sns.FacetGrid(tips, col="time", row="smoker",
                  height=3, margin_titles=True)                       # grid of empty axes
g.map_dataframe(sns.histplot, x="total_bill")                         # draw a histogram in each
g.set_axis_labels("Total bill ($)", "Count")
g.add_legend()
g.savefig("plots/s08_facetgrid.png", dpi=150)
plt.show()

# -----------------------------------------------------------------------------
# S9. COLOR PALETTES
# -----------------------------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(15, 3))
for ax, name in zip(axes, ["Set2", "viridis", "coolwarm"]):
    pal = sns.color_palette(name, 8)                                  # 8 colors from the palette
    ax.imshow([list(range(8))], cmap=sns.color_palette(name, as_cmap=True), aspect="auto")
    ax.set_title(name)
    ax.axis("off")
finish(fig, "s09_palettes")
# Rules of thumb:
#   qualitative (Set2, Set3, tab10)  -> unordered categories
#   sequential  (viridis, YlGnBu)    -> low-to-high values
#   diverging   (coolwarm, RdBu)     -> values around a meaningful midpoint (e.g. 0)

sns.set_palette("pastel")                                             # change default palette
fig, ax = plt.subplots(figsize=(7, 5))
sns.boxplot(data=tips, x="day", y="tip", hue="day",
            palette="Set3", legend=False, ax=ax)                      # palette for one plot
finish(fig, "s09_boxplot_palette")

# -----------------------------------------------------------------------------
# S10. CUSTOMIZING SEABORN WITH MATPLOTLIB
# -----------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(8, 5))
sns.boxplot(data=tips, x="day", y="total_bill", ax=ax)
ax.set_title("Bills by Day", fontsize=14)                             # matplotlib title
ax.set_xlabel("")                                                     # remove x label
ax.axhline(tips["total_bill"].mean(), color="red",
           linestyle="--", label="Overall mean")                      # mean reference line
ax.legend()
sns.despine(ax=ax)                                                    # remove top/right spines
plt.setp(ax.get_xticklabels(), rotation=45)                           # rotate tick labels
finish(fig, "s10_customized")

# Figure-level functions return a grid object; customize through it
g = sns.catplot(data=tips, x="day", y="tip", kind="bar", col="time")
g.set_titles("{col_name}")                                            # facet titles
g.figure.suptitle("Tips", y=1.03)                                     # overall title
g.savefig("plots/s10_catplot_custom.png", dpi=150)
plt.show()

# -----------------------------------------------------------------------------
# S11. WIDE vs LONG DATA (seaborn prefers long/tidy format)
# -----------------------------------------------------------------------------
wide = pd.DataFrame({"month": range(1, 7),
                     "sales": [10, 12, 15, 14, 18, 20],
                     "costs": [8, 9, 11, 12, 13, 15]})
long = wide.melt(id_vars="month",                                     # keep this column
                 var_name="metric", value_name="amount")              # stack the others
fig, ax = plt.subplots(figsize=(7, 5))
sns.lineplot(data=long, x="month", y="amount", hue="metric",
             marker="o", ax=ax)
ax.set_title("Wide -> long with melt()")
finish(fig, "s11_melt")

# =============================================================================
# PART 3: COMBINED DASHBOARD (matplotlib layout + seaborn plots)
# =============================================================================
sns.set_theme(style="whitegrid")
fig, axes = plt.subplots(2, 2, figsize=(13, 10))

sns.histplot(tips, x="total_bill", kde=True, ax=axes[0, 0])
axes[0, 0].set_title("Distribution of bills")

sns.boxplot(tips, x="day", y="tip", hue="sex", ax=axes[0, 1])
axes[0, 1].set_title("Tips by day")

sns.scatterplot(tips, x="total_bill", y="tip", hue="time", ax=axes[1, 0])
axes[1, 0].set_title("Bill vs tip")

sns.heatmap(tips.select_dtypes("number").corr(), annot=True,
            cmap="coolwarm", ax=axes[1, 1])
axes[1, 1].set_title("Correlations")

fig.suptitle("Restaurant Tips Overview", fontsize=18)                 # dashboard title
finish(fig, "overview_dashboard")

print("Done. All figures saved in the 'plots/' folder.")