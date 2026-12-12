def clean_tests(tests_df):
    """
    Given a dataset, replaces the labels for certain countries in order to
    align them with the labels from other datasets.
    """
    return tests_df.replace({
        'Location.Country': {'USSR': 'Russia', 'USA': 'United States',
                             'UKG': 'United Kingdom', 'FRANCE': 'France',
                             'CHINA': 'China', 'PAKIST': 'Pakistan',
                             'INDIA': 'India'}
    })


def clean_dispute(dispute_df):
    """
    Given a dataset containing an extensive record of international conflicts
    from 1816 to 2014, filters the dataset to only track disputes from 1930
    to 2014 (inclusive) that involved at least one state that was/would
    become a nuclear power.
    """
    countries = ['United States', 'Russia', 'United Kingdom', 'China',
                 'Pakistan', 'India', 'North Korea', 'South Africa',
                 'France']
    dispute_df = dispute_df[(dispute_df['styear'] >= 1930) &
                            (dispute_df['styear'] <= 2014)]
    dispute_df = dispute_df.replace({
        'stabb': {'USR': 'Russia', 'USA': 'United States',
                  'UKG': 'United Kingdom', 'RUS': 'Russia',
                  'FRN': 'France', 'CHN': 'China',
                  'PAK': 'Pakistan', 'IND': 'India',
                  'PRK': 'North Korea', 'SAF': 'South Africa'}})
    dispute_df = dispute_df[dispute_df['stabb'].isin(countries)]
    return dispute_df


def merge_conflict_stockpile_correlation(dispute_df, stockpile_df):
    """
    Given a dataset containing international dispute data and another
    containing nuclear stockpile data, merges the datasets based on
    matching country-year columns, with all data from stockpile being
    retained if there isn't a match in the dispute dataset. Returns
    the merged dataset with all missing values filled by 0.
    """
    dispute_df = clean_dispute(dispute_df)
    dispute_df = (
        dispute_df.groupby(['stabb', 'styear'])
        .agg(max_hostility=('hiact', 'max'),
             num_conflicts=('dispnum', 'nunique'))
    )
    dispute_df = dispute_df.reset_index()
    merged = stockpile_df.merge(dispute_df, left_on=['Entity', 'Year'],
                                right_on=['stabb', 'styear'], how='left')
    merged = merged.drop(columns=['stabb', 'styear'])
    merged = merged[merged['Entity'] != 'World']
    merged = merged.fillna(0)
    return merged


def merge_tests_and_stockpile(tests_df, stockpile_df):
    """
    Given a dataset containing information about all nuclear recorded nuclear
    tests and another containing nuclear stockpile data, merges the datasets
    based on matching country-year columns, with all data from stockpile being
    retained if there isn't a match in the tests dataset. Returns the merged
    dataset with all missing values filled by 0.
    """
    stockpile_df2 = stockpile_df[stockpile_df['Year'] <= 1998]
    tests_df2 = tests_df[['Location.Country', 'Date.Year']]
    tests_df2 = (
        tests_df2.groupby(['Location.Country', 'Date.Year']).size()
        .reset_index()
    )
    tests_df2 = tests_df2.rename(columns={0: 'Test Count'})
    merged = stockpile_df2.merge(tests_df2, left_on=['Entity', 'Year'],
                                 right_on=['Location.Country', 'Date.Year'],
                                 how='left')
    merged = merged.drop(columns=['Location.Country', 'Date.Year'])
    merged = merged.fillna(0)
    return merged


def track_conflicts_among_nuclear_states(merged, dispute_df):
    """
    Given a merged dataset and the original disputes dataset, creates and
    returns a new dataset that tracks the number of conflicts a nuclear state
    engaged in with another nuclear state per year (if any) and plots the
    maximum dispute level reached in those conflicts (if any) for every
    nuclear-armed state across the available range of years.
    """
    merged = merged.copy()
    dispute_df = dispute_df.copy()
    dispute_df = clean_dispute(dispute_df)
    dispute_df = dispute_df.loc[:, ['stabb', 'styear', 'hiact', 'dispnum',
                                    'sidea']]
    merged['is_armed'] = merged['Number of nuclear warheads'] > 0
    dispute_df = dispute_df.merge(merged, left_on=['stabb', 'styear'],
                                  right_on=['Entity', 'Year'], how='inner')
    dispute_df = dispute_df[dispute_df['is_armed']]
    dispute_df = dispute_df.loc[:, ['Entity', 'Year', 'hiact', 'dispnum',
                                    'sidea']]
    npc1 = dispute_df.groupby('dispnum')['Entity'].nunique().reset_index()
    npc1['multiple_nps'] = (npc1['Entity'] > 1).astype(int)
    dispute_df = dispute_df.merge(npc1[['dispnum', 'multiple_nps']],
                                  on='dispnum', how='inner')
    dispute_df = dispute_df[dispute_df['multiple_nps'] == 1]
    npc2 = dispute_df.groupby('dispnum')['sidea'].nunique().reset_index()
    npc2['inpc'] = (npc2['sidea'] > 1).astype(int)
    dispute_df = dispute_df.merge(npc2[['dispnum', 'inpc']], on='dispnum',
                                  how='inner')
    dispute_df = dispute_df[dispute_df['inpc'] == 1]
    dispute_df = dispute_df.drop_duplicates(['Entity', 'Year', 'dispnum'])
    npc_df = dispute_df.groupby(['Entity', 'Year']).agg(
        num_conflicts=('dispnum', 'nunique'), num_inpc=('inpc', 'sum'),
        max_hostility=('hiact', 'max')
    ).reset_index()
    temp = merged.loc[merged['is_armed'] & (merged['Year'] <= 2014) &
                      (merged['Entity'] != 'World'), ['Entity', 'Year']]
    npc_df = temp.merge(npc_df, on=['Entity', 'Year'], how='left')
    npc_df = npc_df.drop(columns='num_conflicts')
    npc_df[['num_inpc', 'max_hostility']] = (
        npc_df[['num_inpc', 'max_hostility']]
        .fillna(0)
        .astype(int)
    )
    return npc_df


def conflicts_stockpiles_tests_merged(ts_df, cs_df, year):
    """
    Given two merged datasets, merges the two datasets into a single dataset
    that contains relevant information from all three initial datasets (testing
    activity, arsenal sizes, and global disputes) for all country-year
    combinations of nuclear-armed states.
    """
    ts_df = ts_df.drop(columns=['Number of nuclear warheads', 'Code'])
    merged = ts_df.merge(cs_df, on=['Entity', 'Year'], how='inner')
    merged = merged[merged['Entity'] != 'World']
    merged['timespan'] = (merged['Year'] // year) * year
    merged = merged.groupby(['Entity', 'timespan']).agg(
        num_conflicts=('num_conflicts', 'sum'),
        max_hostility=('max_hostility', 'max'),
        avg_warheads=('Number of nuclear warheads', 'mean'),
        test_count=('Test Count', 'sum')
    ).reset_index()
    return merged
