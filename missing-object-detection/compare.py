# compare.py

def find_missing(reference_objects, current_objects):

    ref_set = set(reference_objects)
    curr_set = set(current_objects)

    missing = list(ref_set - curr_set)

    return missing
