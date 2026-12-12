import pandas as pd
import geopandas as gpd
import matplotlib.pyplot as plt
import seaborn as sns
from shapely.geometry import Point
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import IsolationForest

from nuclear_analysis.python.data_processing import (
    clean_tests,
    merge_conflict_stockpile_correlation,
    merge_tests_and_stockpile,
    track_conflicts_among_nuclear_states,
    conflicts_stockpiles_tests_merged
)

sns.set_theme(style="white", font='arial', font_scale=1.7)


def plot_nuclear_tests(tests_df, map_data):
    """
    Given a dataset containing information about all nuclear recorded nuclear
    tests and another geospatial dataset of the world map, plots the
    locations of every recorded nuclear tests onto their corresponding
    location on the map.
    """
    coordinates = zip(tests_df['Location.Coordinates.Longitude'],
                      tests_df['Location.Coordinates.Latitude'])
    tests_df['coordinates'] = [Point(lon, lat) for lon, lat in coordinates]
    tests_gdf = gpd.GeoDataFrame(tests_df, geometry='coordinates',
                                 crs='EPSG:4326')
    fig, ax = plt.subplots(figsize=(15, 10))
    map_data.plot(ax=ax, color='lightgrey', edgecolor='black')
    tests_gdf.plot(ax=ax, column='Data.Yield.Upper',
                   markersize=tests_gdf['Data.Yield.Upper'] ** 0.5, alpha=0.7,
                   cmap='plasma')
    ax.set_axis_off()
    plt.title('Location of Every Nuclear Bomb Detonated')
    plt.savefig('nuclear_analysis/plots/global_tests.png', dpi=300,
                bbox_inches='tight')
    plt.close(fig)


def plot_test_stockpile_correlation(df, country):
    """
    Given a merged dataset and a country, plots a dual-axis graph that tracks
    the country's stockpile count in red and the number of tests it conducted
    in blue. Both plots share a common x-axis, which represents years.
    """
    fig, ax1 = plt.subplots(figsize=(15, 10))
    df2 = df[df['Entity'] == country]
    sns.lineplot(x='Year', y='Number of nuclear warheads', ax=ax1, color='red',
                 data=df2)
    ax1.set_ylabel('Number of Nuclear Warheads', color='red')
    ax2 = ax1.twinx()
    sns.lineplot(x='Year', y='Test Count', ax=ax2, color='blue', data=df2)
    ax2.set_ylabel('Test Count', color='blue')
    plt.title(country + ': Testing Activity and Arsenal Size by Year')
    plt.savefig('nuclear_analysis/plots/' + country + 'test_stockpile.png',
                bbox_inches='tight')
    plt.close(fig)


def plot_inner_nuclear_conflict_frequency(npc_df, conflict_df):
    """
    Given two datasets, plots the number of disputes that involved at least
    two nuclear-armed states on opposing sides on the same graph as the
    number of disputes between nuclear-armed states and non-nuclear states.
    Both are plotted as line graphs with respect to time, and their respective
    lines are marked in different colors to differentiate them.
    """
    npc_df = npc_df.copy()
    npc_df = npc_df.groupby('Year')['num_inpc'].sum().reset_index()
    conflict_df = conflict_df.copy()
    conflict_df = (
        conflict_df.groupby('Year')['num_conflicts'].sum()
        .reset_index()
    )
    last_year = min(npc_df['Year'].max(), conflict_df['Year'].max())
    npc_df = npc_df[npc_df['Year'] <= last_year]
    conflict_df = conflict_df[conflict_df['Year'] <= last_year]
    fig, ax = plt.subplots(figsize=(15, 10))
    sns.lineplot(x='Year', y='num_inpc', data=npc_df, ax=ax, color='blue',
                 label='Inner-Nuclear Conflicts')
    sns.lineplot(x='Year', y='num_conflicts', data=conflict_df, ax=ax,
                 color='red', label='All Nuclear-Power Conflicts')
    plt.legend(title='Conflict Category', loc='upper left')
    plt.ylabel('Number of Conflicts')
    plt.title('Number of Conflicts Over Time')
    plt.savefig('nuclear_analysis/plots/inner_nuclear_conflict_count.png',
                bbox_inches='tight')
    plt.close(fig)


def plot_inner_nuclear_conflict_levels(npc_df, conflict_df):
    """
    Given two datasets, plots the average levels of hostility reached in
    conflicts that involved at least two nuclear-armed states on opposing
    sides on the same graph as the average levels of hostility reached in
    conflicts between nuclear-armed states and non-nuclear states. Both are
    plotted as line graphs with respect to time, their respective lines are
    marked in different colors to differentiate them.
    """
    npc_df = npc_df.copy()
    npc_df = npc_df.groupby('Year')['max_hostility'].mean().reset_index()
    conflict_df = conflict_df.copy()
    conflict_df = (
        conflict_df.groupby('Year')['max_hostility'].mean()
        .reset_index()
    )
    last_year = min(npc_df['Year'].max(), conflict_df['Year'].max())
    npc_df = npc_df[npc_df['Year'] <= last_year]
    conflict_df = conflict_df[conflict_df['Year'] <= last_year]
    fig, ax = plt.subplots(figsize=(15, 10))
    sns.lineplot(x='Year', y='max_hostility', data=npc_df, ax=ax, color='blue',
                 label='Inner-Nuclear Conflicts')
    sns.lineplot(x='Year', y='max_hostility', data=conflict_df, ax=ax,
                 color='red', label='All Nuclear-Power Conflicts')
    plt.legend(title='Conflict Category', loc='upper right')
    plt.ylabel('Average Hostility Level')
    plt.title('Average Conflict Hostility Over Time')
    plt.savefig('nuclear_analysis/plots/inner_nuclear_conflict_level.png',
                bbox_inches='tight')
    plt.close(fig)


def find_ideal_k(df):
    """
    Given a dataframe, creates multiple K-Means models using a range of
    different K values (1-11) and fits them over the dataset. Plots the
    inertias of the different K values in order to determine the ideal
    K value for the particular dataset.
    """
    X = df[['num_conflicts', 'max_hostility', 'avg_warheads', 'test_count']]
    scaler = StandardScaler()
    X = scaler.fit_transform(X)
    inertias = []
    for i in range(1, 11):
        k_means = KMeans(n_clusters=i, random_state=42, n_init='auto')
        k_means.fit(X)
        inertias.append(k_means.inertia_)
    plt.plot(range(1, 11), inertias)
    plt.title('The Elbow Method')
    plt.xlabel('# of Clusters')
    plt.ylabel('Inertia')
    plt.savefig('nuclear_analysis/plots/elbow_method.png', dpi=300,
                bbox_inches='tight')
    plt.close()


def state_clusters(df):
    """
    Given a dataframe, creates clusters/categories of different nuclear-armed
    states. Each cluster is comprised of states with (relatively) similar
    attributes in terms of the number of conflicts they engaged in, the max
    hostility reached in those conflicts, their average arsenal size, and the
    number of tests they conducted during a certain timespan.
    """
    df = df.copy()
    X = df[['num_conflicts', 'max_hostility', 'avg_warheads', 'test_count']]
    scaler = StandardScaler()
    X = scaler.fit_transform(X)
    k_means = KMeans(n_clusters=3, random_state=42, n_init=10)
    df = df.copy()
    df['Cluster'] = k_means.fit_predict(X)
    df = df.replace({'Cluster': {0: 1, 1: 2, 2: 3}})
    return df


def plot_state_clusters(df):
    """
    Given a dataframe, creates a visualization that depicts every nuclear-armed
    nation's cluster category and its distance from other states, including
    those that fall into the same category as well as those in
    other categories.
    """
    df2 = df.copy()
    df2 = df2.rename(columns={'test_count': 'Test Count'})
    fig, ax = plt.subplots(figsize=(15, 10))
    sns.scatterplot(x='avg_warheads', y='num_conflicts', size='Test Count',
                    hue='Cluster', data=df2, alpha=0.7, ax=ax, legend=True,
                    sizes=(50, 450), palette='deep')
    plt.title('Nuclear State Clusters')
    plt.xlabel('Average Arsenal Size')
    plt.ylabel('Number of Conflicts Engaged In')
    sns.move_legend(ax, 'upper left', bbox_to_anchor=(1.02, 1))
    plt.savefig('nuclear_analysis/plots/state_clusters.png', dpi=300,
                bbox_inches='tight')
    plt.close(fig)


def inc_anomalies(df):
    """
    Given a dataframe, finds anomalies that stand out from the rest of
    the values in the dataset. A nuclear state is considered an "anomaly"
    on the basis of the number of conflicts it engaged in with other
    nuclear states as well as the maximum level of hostiility reached in
    those conflicts.
    """
    df = df.copy()
    model = IsolationForest(n_estimators=100, contamination=0.02,
                            random_state=42)
    X = df[['num_inpc', 'max_hostility']]
    model.fit(X)
    df['anomaly'] = model.predict(X)
    detected_anomalies = df[df['anomaly'] == -1]
    print(len(df[df['anomaly'] == -1]) / len(df) * 100)
    return detected_anomalies


def plot_anomalies(df, anomaly_df):
    """
    Plots the identified anomalies (from anomaly_df) against the original
    dataset (df).
    """
    fig, ax = plt.subplots(figsize=(15, 10))
    sns.scatterplot(x='num_inpc', y='max_hostility', data=df,
                    color='black', ax=ax, alpha=0.7, label='All Observations')
    sns.scatterplot(x='num_inpc', y='max_hostility', data=anomaly_df,
                    color='red', ax=ax, label='Anomalies')
    plt.title('Visualizing Anomalies')
    plt.xlabel('Number of Inner-Nuclear Conflicts')
    plt.ylabel('Max Hostility Reached')
    plt.legend(loc='upper left')
    plt.savefig('nuclear_analysis/plots/anomalies.png', dpi=300,
                bbox_inches='tight')
    plt.close(fig)


def main():
    NUCLEAR_TESTS_FILE = 'data/nuclear_explosions.csv'
    STOCKPILE_FILE = 'data/nuclear-warhead-stockpiles.csv'
    DISPUTE_FILE = 'data/MIDB 5.0.csv'
    MAP_DATA_FILE = 'data/map_data/ne_50m_admin_0_countries.shp'

    tests_df = pd.read_csv(NUCLEAR_TESTS_FILE)
    stockpile_df = pd.read_csv(STOCKPILE_FILE)
    dispute_df = pd.read_csv(DISPUTE_FILE)
    map_data = gpd.read_file(MAP_DATA_FILE)
    tests_df = clean_tests(tests_df)
    stockpile_df = stockpile_df[stockpile_df['Entity'] != 'Israel']

    plot_nuclear_tests(tests_df, map_data)

    merged_df1 = merge_tests_and_stockpile(tests_df, stockpile_df)
    merged_df2 = merge_conflict_stockpile_correlation(dispute_df, stockpile_df)
    npc_df = track_conflicts_among_nuclear_states(merged_df2, dispute_df)
    plot_inner_nuclear_conflict_frequency(npc_df, merged_df2)
    plot_inner_nuclear_conflict_levels(npc_df, merged_df2)
    plot_test_stockpile_correlation(merged_df1, 'United States')
    plot_test_stockpile_correlation(merged_df1, 'Russia')
    plot_test_stockpile_correlation(merged_df1, 'China')
    plot_test_stockpile_correlation(merged_df1, 'France')

    anomaly_df = inc_anomalies(npc_df)
    print(anomaly_df)
    plot_anomalies(npc_df, anomaly_df)
    merged_df3 = conflicts_stockpiles_tests_merged(merged_df1, merged_df2, 5)
    find_ideal_k(merged_df3)
    nsc = state_clusters(merged_df3)
    print(nsc[nsc['Cluster'] == 1])
    print(nsc[nsc['Cluster'] == 2])
    print(nsc[nsc['Cluster'] == 3])
    plot_state_clusters(nsc)


if __name__ == '__main__':
    main()
