# my_list = []

# for num in range(10, 100, 2):
#     my_list.append(num)

from random import randint

my_list = [randint(1, 100) for num in range(100)]

print(my_list)
