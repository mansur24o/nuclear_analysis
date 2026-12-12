## Required Installations ##

    This project requires the following libraries to run:
        - pandas
        - geopandas
        - shapely
        - matplotlib
        - seaborn
        - scikit-learn
    For convenience, you can install all of them at once with this line (only if you don't already have them):
    "p install pandas geopandas matplotlib seaborn shapely scikit-learn"

## File Overview ##

    - main.py: runs the main part of the project, including data processing, analysis, and creating visualizations.
    - data_processing.py: contains methods for cleaning, processing, and merging the initial nuclear testing, stockpile size, and international conflict datasets. These methods are used directly in main.py.
    - tests.py: contains tests for verifying that project's data processing functions work as intended.
    - visualizations.py: generates visualizations for the project. Note: this file was primarily used in my initial EDA, and it is not necessary to use/run it for the main part of my analysis.

## Datasets ##

    - MIDB 5.0.csv: contains data on international conflicts/disputes.
    - nuclear_explosions.csv: contains historical nuclear testing data.
    - nuclear-warhead-stockpiles.csv: contains historical nuclear arsenal estimate data.
    - map_data/: contains map data for the globe. All of its shapefile components must remain in the same directory.

## Instructions ##

    1. Download the afforementioned libraries (if necessary).
    2. Clone (or download) the repository.
    3. Open a terminal in the project's root directory (nuclear_analysis_project/)
    4. Run main using the line: python -m python.main
    5. Run tests using the line: python -m python.tests
