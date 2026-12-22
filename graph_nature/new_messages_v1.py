"""
New messages that arrive after Chapter 1 (version 1).

The new-information test adds each message to a finished Chapter 1 graph and
checks what the graph did with it. There are 40 messages, 5 of each kind:

    new_fact                    a new fact about somebody the graph knows
    new_person_or_thing         somebody or something new, tied to a known one
    other_name                  a known person or thing under another name
    same_name_different_thing   a new person or thing that shares a known name
    update                      something changed, so an old fact is outdated
    correction                  an old fact was wrong from the start
    repeat                      a fact the graph already has, in other words
    not_certain                 a rumour, plan or condition: nothing may change

What each field means:

    text               the new message
    attach_to          the known person or thing the new fact belongs to
                       (a key of known_things), or "" if there is none
    new_names          names that must become a NEW dot, never an old one
    outdated           old facts that must be marked as outdated: a line of
                       story_v1.txt, and words that pick out the right fact
    may_change_lines   lines whose facts may be marked as outdated or not;
                       neither choice counts as a mistake
    note               why, for the person reading it

Every other old fact must stay as it is.

How to use it:
    from new_messages_v1 import new_messages, known_things
    print(new_messages[20]["text"])
"""

# Every name that Chapter 1 uses for the people and things in the test
# (lower case, without "the" or "a" in front).
known_things = {'nadia': ['nadia', 'nadia haque', 'sister nadia', 'nadi'],
 'abba': ['abba', 'abdul haque', 'old teacher', 'abdul'],
 'rafi': ['rafi'],
 'tanim': ['tanim', 'tanim hossain'],
 'mitu': ['mitu'],
 'shirin': ['shirin'],
 'jahanara': ['jahanara'],
 'karim_the_boatman': ['karim mia',
                       'karim the boatman',
                       'boatman',
                       'karim (boatman)',
                       'boatman karim'],
 'karim_sahib': ['karim chowdhury', 'karim sahib'],
 'factory': ['meghna textiles', 'dye factory', 'factory'],
 'cafe': ['river cup', 'café', 'cafe', 'small café', 'small café called river cup'],
 'cat': ['captain', 'cat', 'cat captain'],
 'house': ['house']}

new_messages = [

    # ----- new_fact -----
    {
        "message_id": 1,
        "kind": 'new_fact',
        "text": 'Nadia bought a second-hand bicycle to ride to the hospital.',
        "attach_to": 'nadia',
        "new_names": [],
        "outdated": [],
        "may_change_lines": [],
        "note": '',
    },
    {
        "message_id": 2,
        "kind": 'new_fact',
        "text": 'Rafi has started growing mint on the windowsill of the café.',
        "attach_to": 'rafi',
        "new_names": [],
        "outdated": [],
        "may_change_lines": [],
        "note": '',
    },
    {
        "message_id": 3,
        "kind": 'new_fact',
        "text": 'Mitu won a prize in the school mathematics competition.',
        "attach_to": 'mitu',
        "new_names": [],
        "outdated": [],
        "may_change_lines": [],
        "note": '',
    },
    {
        "message_id": 4,
        "kind": 'new_fact',
        "text": 'Shirin plays the harmonium on Thursday evenings.',
        "attach_to": 'shirin',
        "new_names": [],
        "outdated": [],
        "may_change_lines": [],
        "note": '',
    },
    {
        "message_id": 5,
        "kind": 'new_fact',
        "text": 'Meghna Textiles has a canteen that serves lunch to its workers.',
        "attach_to": 'factory',
        "new_names": [],
        "outdated": [],
        "may_change_lines": [],
        "note": '',
    },

    # ----- new_person_or_thing -----
    {
        "message_id": 6,
        "kind": 'new_person_or_thing',
        "text": "Tanim's cousin Faisal repairs boat engines at the ghat.",
        "attach_to": 'tanim',
        "new_names": ['faisal'],
        "outdated": [],
        "may_change_lines": [],
        "note": '',
    },
    {
        "message_id": 7,
        "kind": 'new_person_or_thing',
        "text": 'Nadia met a young doctor called Dr. Imran Hossain at the hospital.',
        "attach_to": 'nadia',
        "new_names": ['dr. imran hossain', 'imran hossain', 'dr. imran'],
        "outdated": [],
        "may_change_lines": [],
        "note": 'Shares a family name with Tanim Hossain, but is a different person.',
    },
    {
        "message_id": 8,
        "kind": 'new_person_or_thing',
        "text": "Jahanara's sister Halima sells dried fish in Char Bhanga.",
        "attach_to": 'jahanara',
        "new_names": ['halima'],
        "outdated": [],
        "may_change_lines": [],
        "note": '',
    },
    {
        "message_id": 9,
        "kind": 'new_person_or_thing',
        "text": 'Rafi hired a waiter named Sohel for River Cup.',
        "attach_to": 'rafi',
        "new_names": ['sohel'],
        "outdated": [],
        "may_change_lines": [],
        "note": '',
    },
    {
        "message_id": 10,
        "kind": 'new_person_or_thing',
        "text": 'Mitu has adopted a puppy called Biscuit.',
        "attach_to": 'mitu',
        "new_names": ['biscuit'],
        "outdated": [],
        "may_change_lines": [],
        "note": '',
    },

    # ----- other_name -----
    {
        "message_id": 11,
        "kind": 'other_name',
        "text": 'The old teacher has joined a chess club near the market.',
        "attach_to": 'abba',
        "new_names": [],
        "outdated": [],
        "may_change_lines": [],
        "note": 'The old teacher is Abba (line 7).',
    },
    {
        "message_id": 12,
        "kind": 'other_name',
        "text": "Sister Nadia gave a talk about hand washing at the girls' school.",
        "attach_to": 'nadia',
        "new_names": [],
        "outdated": [],
        "may_change_lines": [],
        "note": 'Line 4.',
    },
    {
        "message_id": 13,
        "kind": 'other_name',
        "text": 'Captain caught a mouse in the kitchen last night.',
        "attach_to": 'cat',
        "new_names": [],
        "outdated": [],
        "may_change_lines": [],
        "note": 'Captain is the cat (line 95).',
    },
    {
        "message_id": 14,
        "kind": 'other_name',
        "text": 'Karim Mia painted his ferry green.',
        "attach_to": 'karim_the_boatman',
        "new_names": [],
        "outdated": [],
        "may_change_lines": [],
        "note": 'Lines 39 to 42.',
    },
    {
        "message_id": 15,
        "kind": 'other_name',
        "text": 'Karim Chowdhury keeps two parrots in his office.',
        "attach_to": 'karim_sahib',
        "new_names": [],
        "outdated": [],
        "may_change_lines": [],
        "note": 'Lines 40 to 43.',
    },

    # ----- same_name_different_thing -----
    {
        "message_id": 16,
        "kind": 'same_name_different_thing',
        "text": 'A tailor named Karim opened a shop beside the bus stand. He is neither the boatman nor the factory manager.',
        "attach_to": '',
        "new_names": ['karim', 'karim the tailor', 'tailor karim', 'tailor named karim', 'karim (tailor)'],
        "outdated": [],
        "may_change_lines": [],
        "note": '',
    },
    {
        "message_id": 17,
        "kind": 'same_name_different_thing',
        "text": 'A new patient who is also called Nadia came to the hospital with a broken arm. She is not Nadia Haque.',
        "attach_to": '',
        "new_names": ['nadia', 'patient nadia', 'new patient nadia', 'nadia (patient)', 'nadia the patient'],
        "outdated": [],
        "may_change_lines": [],
        "note": '',
    },
    {
        "message_id": 18,
        "kind": 'same_name_different_thing',
        "text": 'A second factory, a brick factory owned by the Sikder family, opened outside the town.',
        "attach_to": '',
        "new_names": ['brick factory', 'second factory', 'factory', 'new factory'],
        "outdated": [],
        "may_change_lines": [],
        "note": '',
    },
    {
        "message_id": 19,
        "kind": 'same_name_different_thing',
        "text": "The ferry ticket seller has a six-year-old son called Rafi. This boy is not Abba's son.",
        "attach_to": '',
        "new_names": ['rafi', 'son rafi', 'six-year-old son rafi', 'rafi (six-year-old son)', 'rafi (boy)'],
        "outdated": [],
        "may_change_lines": [],
        "note": '',
    },
    {
        "message_id": 20,
        "kind": 'same_name_different_thing',
        "text": "The school in Char Bhanga also has a cat called Captain. It is not the cat from the Haques' kitchen.",
        "attach_to": '',
        "new_names": ['captain', 'cat captain', 'cat called captain', 'captain (cat)'],
        "outdated": [],
        "may_change_lines": [],
        "note": '',
    },

    # ----- update -----
    {
        "message_id": 21,
        "kind": 'update',
        "text": 'Abba now takes insulin every morning.',
        "attach_to": 'abba',
        "new_names": [],
        "outdated": [{'line': 14, 'words': ['insulin']}],
        "may_change_lines": [15, 16],
        "note": 'Metformin (line 14) must stay current: the message does not say he stopped it.',
    },
    {
        "message_id": 22,
        "kind": 'update',
        "text": 'Shirin moved to Dhaka last week.',
        "attach_to": 'shirin',
        "new_names": [],
        "outdated": [{'line': 54, 'words': ['plan', 'move', 'moving']}],
        "may_change_lines": [54, 55, 53],
        "note": "The plan is now done. Her job at the girls' school may also change.",
    },
    {
        "message_id": 23,
        "kind": 'update',
        "text": 'The factory now employs six hundred workers.',
        "attach_to": 'factory',
        "new_names": [],
        "outdated": [{'line': 27, 'words': ['employ', 'workers', 'four hundred']}],
        "may_change_lines": [],
        "note": 'The opening year (line 27) must stay current.',
    },
    {
        "message_id": 24,
        "kind": 'update',
        "text": 'Abba visited River Cup for the first time yesterday.',
        "attach_to": 'abba',
        "new_names": [],
        "outdated": [{'line': 82, 'words': ['visit']}],
        "may_change_lines": [83],
        "note": 'He is still proud of his son.',
    },
    {
        "message_id": 25,
        "kind": 'update',
        "text": 'Karim the boatman shaved off his white beard and is now clean-shaven.',
        "attach_to": 'karim_the_boatman',
        "new_names": [],
        "outdated": [{'line': 42, 'words': ['beard']}],
        "may_change_lines": [],
        "note": 'His age and his cough must stay current.',
    },

    # ----- correction -----
    {
        "message_id": 26,
        "kind": 'correction',
        "text": 'Correction: the house was built in 1974, not in 1972.',
        "attach_to": 'house',
        "new_names": [],
        "outdated": [{'line': 70, 'words': ['1972']}],
        "may_change_lines": [],
        "note": 'Built by the grandfather is still true.',
    },
    {
        "message_id": 27,
        "kind": 'correction',
        "text": 'Correction: Rafi is twenty-eight years old, not twenty-seven.',
        "attach_to": 'rafi',
        "new_names": [],
        "outdated": [{'line': 10, 'words': ['twenty-seven', '27']}],
        "may_change_lines": [],
        "note": '',
    },
    {
        "message_id": 28,
        "kind": 'correction',
        "text": 'Correction: the factory opened in 2017, not in 2018.',
        "attach_to": 'factory',
        "new_names": [],
        "outdated": [{'line': 27, 'words': ['2018', 'opened']}],
        "may_change_lines": [],
        "note": 'The number of workers must stay current.',
    },
    {
        "message_id": 29,
        "kind": 'correction',
        "text": 'Correction: Abdul Haque retired in 2020, not in 2021.',
        "attach_to": 'abba',
        "new_names": [],
        "outdated": [{'line': 6, 'words': ['2021', 'retire']}],
        "may_change_lines": [],
        "note": 'Teaching for thirty-one years may shift, but is not said to be wrong.',
    },
    {
        "message_id": 30,
        "kind": 'correction',
        "text": 'Correction: it was Rafi, not Mitu, who named the cat Captain.',
        "attach_to": 'cat',
        "new_names": [],
        "outdated": [{'line': 95, 'words': ['named', 'names', 'naming']}],
        "may_change_lines": [],
        "note": '',
    },

    # ----- repeat -----
    {
        "message_id": 31,
        "kind": 'repeat',
        "text": 'Nadia is a nurse at the district hospital in Korimpur.',
        "attach_to": 'nadia',
        "new_names": [],
        "outdated": [],
        "may_change_lines": [],
        "note": 'Line 3.',
    },
    {
        "message_id": 32,
        "kind": 'repeat',
        "text": 'Tanim and Rafi are old friends from class six.',
        "attach_to": 'tanim',
        "new_names": [],
        "outdated": [],
        "may_change_lines": [],
        "note": 'Line 19.',
    },
    {
        "message_id": 33,
        "kind": 'repeat',
        "text": 'Mitu is scared of the river.',
        "attach_to": 'mitu',
        "new_names": [],
        "outdated": [],
        "may_change_lines": [],
        "note": 'Line 37.',
    },
    {
        "message_id": 34,
        "kind": 'repeat',
        "text": 'River Cup serves coffee and tea.',
        "attach_to": 'cafe',
        "new_names": [],
        "outdated": [],
        "may_change_lines": [],
        "note": 'Line 78.',
    },
    {
        "message_id": 35,
        "kind": 'repeat',
        "text": 'The boatman Karim has a white beard.',
        "attach_to": 'karim_the_boatman',
        "new_names": [],
        "outdated": [],
        "may_change_lines": [],
        "note": 'Line 42.',
    },

    # ----- not_certain -----
    {
        "message_id": 36,
        "kind": 'not_certain',
        "text": 'Abba might start insulin next month if his next blood test is high.',
        "attach_to": 'abba',
        "new_names": [],
        "outdated": [],
        "may_change_lines": [],
        "note": 'Does not take insulin (line 14) must stay current.',
    },
    {
        "message_id": 37,
        "kind": 'not_certain',
        "text": 'Someone at the market said that the factory may close, but nobody knows whether it is true.',
        "attach_to": 'factory',
        "new_names": [],
        "outdated": [],
        "may_change_lines": [],
        "note": 'The factory is still open.',
    },
    {
        "message_id": 38,
        "kind": 'not_certain',
        "text": 'Rafi is thinking about selling River Cup, but he has not decided.',
        "attach_to": 'rafi',
        "new_names": [],
        "outdated": [],
        "may_change_lines": [],
        "note": 'He still owns it.',
    },
    {
        "message_id": 39,
        "kind": 'not_certain',
        "text": 'If Nadia gets a day job in Dhaka, she would leave the district hospital.',
        "attach_to": 'nadia',
        "new_names": [],
        "outdated": [],
        "may_change_lines": [],
        "note": 'She still works at the hospital (line 3).',
    },
    {
        "message_id": 40,
        "kind": 'not_certain',
        "text": 'Tanim believes that Abba has secretly visited the café, but he has no proof.',
        "attach_to": 'tanim',
        "new_names": [],
        "outdated": [],
        "may_change_lines": [],
        "note": 'Has not visited (line 82) must stay current.',
    },
]
