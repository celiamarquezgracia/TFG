url = https://learnbybuilding.ai/tutorial/rag-from-scratch/

'''corpus_of_documents = [
    "Take a leisurely walk in the park and enjoy the fresh air.",
    "Visit a local museum and discover something new.",
    "Attend a live music concert and feel the rhythm.",
    "Go for a hike and admire the natural scenery.",
    "Have a picnic with friends and share some laughs.",
    "Explore a new cuisine by dining at an ethnic restaurant.",
    "Take a yoga class and stretch your body and mind.",
    "Join a local sports league and enjoy some friendly competition.",
    "Attend a workshop or lecture on a topic you're interested in.",
    "Visit an amusement park and ride the roller coasters.",
    "Try painting or drawing to express your creativity.",
    "Volunteer at a community center and make a difference.",
    "Visit a botanical garden and enjoy the floral beauty.",
    "Take a dance class and let loose to the music.",
    "Watch an independent film at a local theater.",
    "Read a book in a cozy café while sipping coffee.",
    "Take a weekend trip to a nearby town and explore.",
    "Do some gardening and connect with nature.",
    "Join a book club and discuss your favorite reads.",
    "Attend a poetry reading or open mic night.",
    "Go stargazing in a quiet place away from city lights.",
    "Participate in a cooking class and master a new dish.",
    "Enjoy a relaxing spa day to recharge yourself.",
    "Visit a flea market or artisan fair and support local crafts.",
    "Try a new sport like paddleboarding or rock climbing."
]'''

corpus_of_documents = [
    "Take a leisurely walk in the park and enjoy the fresh air.",
    "Visit a local museum and discover something new.",
    "Attend a live music concert and feel the rhythm.",
    "Go for a hike and admire the natural scenery.",
    "Have a picnic with friends and share some laughs.",
    "Explore a new cuisine by dining at an ethnic restaurant.",
    "Take a yoga class and stretch your body and mind.",
    "Join a local sports league and enjoy some friendly competition.",
    "Attend a workshop or lecture on a topic you're interested in.",
    "Visit an amusement park and ride the roller coasters."
]

def jaccard_similarity(query, document):
    query = query.lower().split(" ")
    document = document.lower().split(" ")
    intersection = set(query).intersection(set(document))
    union = set(query).union(set(document))

    return len(intersection)/len(union)

def return_response(query, corpus):
    similarities = []
    for doc in corpus:
        similarity = jaccard_similarity(user_input, doc)
        similarities.append(similarity)

    return corpus_of_documents[similarities.index(max(similarities))]

user_prompt = "What is a leisure activity that you like?"
user_input = "I like to hike"

reponse = return_response(user_input, corpus_of_documents)
print(reponse)