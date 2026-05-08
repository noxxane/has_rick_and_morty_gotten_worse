import seaborn as sns
import matplotlib.pyplot as plt
import pandas as pd
from statsmodels.nonparametric.smoothers_lowess import lowess
import matplotlib.ticker as ticker

X = "Overall Episode Number"
Y = "Nielsen Rating"


def correlation(df):
    corr = df[[X, Y]].corr()
    return corr


def lineplot_with_lowess(df):
    sns.set_theme(style="whitegrid")

    lowess_data = lowess(df[Y], df[X], frac=0.1, it=5)

    lowess_x = lowess_data[:, 0]
    lowess_y = lowess_data[:, 1]

    sns.lineplot(data=df, x=X, y=Y)
    plt.plot(lowess_x, lowess_y, color="red", label="LOWESS")

    plt.legend()
    plt.title("Ratings with LOWESS Curve")
    plt.show()


def barplot_with_lowess(df):
    sns.set_theme(style="whitegrid")

    lowess_data = lowess(df[Y], df[X], frac=0.1, it=5)

    lowess_x = lowess_data[:, 0]
    lowess_y = lowess_data[:, 1]

    ax = sns.barplot(
        data=df, x=X, y=Y, alpha=0.5, hue="Season", palette="tab10", legend=False
    )
    plt.plot(lowess_x, lowess_y)

    plt.gca().xaxis.set_major_locator(ticker.MultipleLocator(2))

    plt.legend()
    plt.title("Ratings with LOWESS Curve")
    plt.show()


def regplot(df):
    sns.set_theme(style="whitegrid")

    sns.regplot(data=df, x=X, y=Y)
    plt.show()


def lmplot_with_lowess(df):
    sns.set_theme(style="whitegrid")

    sns.lmplot(data=df, x=X, y=Y, lowess=True)
    plt.show()


if __name__ == "__main__":
    df = pd.read_csv("data.csv")

    barplot_with_lowess(df)
