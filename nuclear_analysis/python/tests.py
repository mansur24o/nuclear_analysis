import pandas as pd
import nuclear_analysis.python.data_processing as data_processing


def test_merge_tests_and_stockpile():
    stockpile_df = pd.DataFrame({
        'Entity': ['United States', 'United States',
                   'United States', 'France', 'France'],
        'Code': ['USA', 'USA', 'USA', 'FRA', 'FRA'],
        'Year': [1995, 1996, 1997, 1995, 2000],
        'Number of nuclear warheads': [1000, 1100, 12, 300, 40000]
    })
    tests_df = pd.DataFrame({
        'Location.Country': ['United States', 'United States',
                             'United States', 'France'],
        'Date.Year': [1995, 1995, 1996, 1995]
    })
    result = data_processing.merge_tests_and_stockpile(tests_df, stockpile_df)

    # Check that years after 1998 are excluded
    assert result['Year'].max() <= 1998

    # Check test counts
    us_1995 = result[(result['Entity'] == 'United States') &
                     (result['Year'] == 1995)]
    assert us_1995['Test Count'].iloc[0] == 2
    us_1996 = result[(result['Entity'] == 'United States') &
                     (result['Year'] == 1996)]
    assert us_1996['Test Count'].iloc[0] == 1

    # Check that years without tests get a zero
    us_1997 = result[(result['Entity'] == 'United States') &
                     (result['Year'] == 1997)]
    assert us_1997['Test Count'].iloc[0] == 0


def test_merge_conflict_stockpile_correlation():
    stockpile_df = pd.DataFrame({
        'Entity': ['United States', 'United States', 'France'],
        'Code': ['USA', 'USA', 'FRA'],
        'Year': [1995, 1996, 1995],
        'Number of nuclear warheads': [1000, 1100, 300]
    })
    dispute_df = pd.DataFrame({
        'stabb': ['United States', 'United States',
                  'United States', 'France'],
        'styear': [1995, 1995, 1995, 1995],
        'dispnum': [10, 10, 11, 12],
        'hiact': [5, 7, 3, 9]
    })
    result = (
        data_processing
        .merge_conflict_stockpile_correlation(dispute_df,
                                              stockpile_df)
    )
    # Check max military action
    us_1995 = result[
        (result['Entity'] == 'United States') &
        (result['Year'] == 1995)
    ]
    assert us_1995['max_hostility'].iloc[0] == 7

    # Check number of unique disputes
    assert us_1995['num_conflicts'].iloc[0] == 2

    # Check years w/o disputes
    us_1996 = result[(result['Entity'] == 'United States') &
                     (result['Year'] == 1996)]
    assert us_1996['max_hostility'].iloc[0] == 0
    assert us_1996['num_conflicts'].iloc[0] == 0

    # Check France
    france_1995 = result[(result['Entity'] == 'France') &
                         (result['Year'] == 1995)]
    assert france_1995['max_hostility'].iloc[0] == 9
    assert france_1995['num_conflicts'].iloc[0] == 1

    # Check that 'World' is excluded from the resulting dataset.
    assert 'World' not in result['Entity']


def test_clean_tests():
    df = pd.DataFrame({'Location.Country': ['USA', 'USSR', 'CHINA',
                                            'FRANCE']})
    result = data_processing.clean_tests(df)

    assert result['Location.Country'].tolist() == [
        'United States', 'Russia', 'China', 'France'
    ]


def test_clean_dispute():
    df = pd.DataFrame({
        'stabb': ['USA', 'CHN', 'CAN', 'USA'],
        'styear': [1945, 2000, 2000, 1920]
    })
    result = data_processing.clean_dispute(df)

    # Checks that the country codes for nuclear states are properly identified
    assert len(result) == 2
    assert result['stabb'].tolist() == ['United States', 'China']
    assert (result['styear'] >= 1930).all()
    assert (result['styear'] <= 2014).all()


def test_conflicts_stockpiles_tests_merged():
    ts_df = pd.DataFrame({
        'Entity': ['United States', 'United States'],
        'Year': [1995, 1996],
        'Number of nuclear warheads': [100, 200],
        'Code': ['USA', 'USA'],
        'Test Count': [2, 3]
    })
    cs_df = pd.DataFrame({
        'Entity': ['United States', 'United States'],
        'Year': [1995, 1996],
        'num_conflicts': [4, 6],
        'max_hostility': [5, 7],
        'Number of nuclear warheads': [100, 200]
    })

    result = (
        data_processing
        .conflicts_stockpiles_tests_merged(ts_df, cs_df, 5)
    )

    # Ensures the merge among the datasets worked properly
    assert result['num_conflicts'].iloc[0] == 10
    assert result['avg_warheads'].iloc[0] == 150
    assert result['test_count'].iloc[0] == 5
    assert result['max_hostility'].iloc[0] == 7


def test_track_conflicts_among_nuclear_states():
    merged = pd.DataFrame({
        'Entity': ['United States', 'Russia', 'France'],
        'Year': [1995, 1995, 1995],
        'Number of nuclear warheads': [1000, 500, 300]
    })
    dispute_df = pd.DataFrame({
        'stabb': ['USA', 'RUS', 'USA', 'FRN'],
        'styear': [1995, 1995, 1995, 1995],
        'dispnum': [1, 1, 2, 2],
        'hiact': [7, 6, 4, 5],
        'sidea': ['A', 'B', 'A', 'A']
    })
    result = data_processing.track_conflicts_among_nuclear_states(
        merged, dispute_df
    )
    us = result[result['Entity'] == 'United States']
    russia = result[result['Entity'] == 'Russia']
    france = result[result['Entity'] == 'France']

    # Checks for the number of inner-nuclear conflicts and the hostility levels
    assert us['num_inpc'].iloc[0] == 1
    assert russia['num_inpc'].iloc[0] == 1
    assert france['num_inpc'].iloc[0] == 0
    assert us['max_hostility'].iloc[0] == 7


def main():
    test_merge_tests_and_stockpile()
    test_merge_conflict_stockpile_correlation()
    test_clean_tests()
    test_clean_dispute()
    test_conflicts_stockpiles_tests_merged()
    test_track_conflicts_among_nuclear_states()

    print('All tests passed')


if __name__ == '__main__':
    main()
