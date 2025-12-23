import pymongo
from pprint import pprint
from decorators import wrapper_decorator


baggage_weight_for_filter = 15
date_for_filter = '2024-09-20' 


def get_collection():
    CONNECTION_STRING = "mongodb://localhost:27017/"

    client = pymongo.MongoClient(CONNECTION_STRING)
    db = client['flights']
    collection = db['booking']

    # show existing collections
    print("Existing collections:", db.list_collection_names())

    return collection

def insert_tickets(collection, file_name: str):
    from json import loads

    tickets = loads(open(file_name).read())
    result = collection.insert_many(tickets)

    print(f'\nInserted {len(result.inserted_ids)} tickets into the collection.')

@wrapper_decorator('All tickets')
def print_tickets(tickets):
    for ticket in tickets:
        pprint(ticket)

@wrapper_decorator(f'Tickets with baggage weight > {baggage_weight_for_filter}')
def filter_print_baggage_weight(collectiom):
    filtered_tickets = collection.find(
        {'Baggage weight': {'$gt': baggage_weight_for_filter}},
        {'Point A': 1, 'Point B': 1, 'Baggage weight': 1, '_id': 0}
    )
    for ticket in filtered_tickets:
        pprint(ticket)

@wrapper_decorator(f'Tickets purchased earlier than {date_for_filter}')
def filtered_print_date(collection):
    filtered_tickets = collection.find(
        {'Date': {'$lt': date_for_filter}},
        {'Point A': 1, 'Point B': 1, 'Date': 1, '_id': 0}
    )
    for ticket in filtered_tickets:
        pprint(ticket)


if __name__ == '__main__':
    collection = get_collection()
    collection.delete_many({})  # Clear existing data
    insert_tickets(collection, 'data.json')
    print_tickets(collection.find({}))
    filter_print_baggage_weight(collection)
    filtered_print_date(collection)

