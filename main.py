"""
Cormac St John
CSE 163 A26
Runs all of the functions required to give results
for the exploratory data analysis portion of the
final project. This takes a large amount of time
the first time this file is run, since the schedules
csv needs to be formatted. Expect to wait at least 10
minutes.
"""


import model_feature_importance
import model_profitability
import testing
import model
import schedule_formatting
import data_cleaning


def main() -> None:
    """
    runs all main methods from
    runnable modules for the final
    project. Additionally creates a
    csv containing a 7-number summary
    of the quantitative variables of
    interest.
    """
    # Running main methods
    model_feature_importance.main()
    model_profitability.main()
    testing.main()

    # Creating a 7-number summary
    rosters = schedule_formatting.get_all_schedules()
    cleaned_rosters = data_cleaning.clean_for_training(rosters)
    tf = model.TRAINING_FEATURES
    tf.remove("location_Home")
    tf.remove("location_Neutral")
    cleaned_rosters[tf].describe().write_csv("7_number_summary.csv")


if __name__ == "__main__":
    main()
