def wrapper_decorator(title: str):
    def actual_decorator(func):
        def wrapper(*args, **kwargs):
            print(f"\n{' ' + title + ' ':=^80}")
            result = func(*args, **kwargs)
            print(f"{'':=^80}\n")
            return result
        return wrapper
    return actual_decorator

