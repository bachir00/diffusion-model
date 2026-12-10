import random

def random_choice(table):
    """Select a random element from the given table (list or dictionary).

    If the table is a list, it returns a random element from the list.
    If the table is a dictionary, it returns a random value from the dictionary.

    Args:
        table (list or dict): The input table from which to select an element.

    Returns:
        The randomly selected element from the table.
    """
    if isinstance(table, list):
        return random.choice(table)
    elif isinstance(table, dict):
        return random.choice(list(table.values()))
    else:
        raise TypeError("Input must be a list or a dictionary.")


# Example usage:
if __name__ == "__main__":
    sample_list = [1, 2, 3, 4, 5]
    sample_dict = {'a': 'Diffusion', 'b': 'Automation', 'c': 'Others'}

    # print("Random choice from list:", random_choice(sample_list))
    print('*' * 20)
    print("Random choice from project:", random_choice(sample_dict))

