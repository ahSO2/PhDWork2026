from datetime import datetime, timedelta
def map_datetime_text_to_object(text):
    date_string = text.split(" ")[0]
    year = date_string.split("-")[0]
    month = date_string.split("-")[1]
    day = date_string.split("-")[2]
    time_string = text.split(" ")[1]
    hours = time_string.split(":")[0]
    minutes = time_string.split(":")[1]
    seconds = time_string.split(":")[2]
    datetime_obj = datetime(int(year), int(month), int(day), int(hours),
                            int(minutes), int(seconds))
    return datetime_obj