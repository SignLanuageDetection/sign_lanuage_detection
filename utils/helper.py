def get_label(index):
    # A-Z, skipping J and Z if dataset excludes them (due to movement)
    return chr(index + 65)
