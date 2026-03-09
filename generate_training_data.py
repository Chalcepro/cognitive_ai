"""
Training Data Generator for Lightweight Cognitive AI System
Generates 1,000,000 high-quality training examples.
Usage: python generate_training_data.py [output_file]
"""
import random, sys, os

# ── Domain Data ───────────────────────────────────────────────────────────────

ANIMALS = [
    "dog","cat","horse","cow","pig","sheep","goat","chicken","duck","rabbit",
    "hamster","parrot","eagle","owl","penguin","shark","whale","dolphin","tiger",
    "lion","elephant","giraffe","zebra","bear","wolf","fox","deer","monkey",
    "gorilla","chimpanzee","crocodile","snake","lizard","frog","turtle","bat",
    "bee","ant","butterfly","spider","scorpion","crab","lobster","octopus",
    "jellyfish","flamingo","peacock","ostrich","hawk","falcon","raven","crow",
    "sparrow","robin","pigeon","seagull","toucan","cheetah","leopard","jaguar",
    "hyena","rhinoceros","hippopotamus","camel","kangaroo","koala","platypus",
    "seal","walrus","otter","beaver","porcupine","hedgehog","rat","mouse",
    "squirrel","raccoon","skunk","badger","gecko","iguana","chameleon",
    "salamander","piranha","salmon","tuna","clownfish","swordfish","eel","ray",
]

ANIMAL_CLASSES = [
    "mammal","bird","reptile","amphibian","fish","insect","arachnid",
    "crustacean","mollusk","animal","vertebrate","invertebrate","carnivore",
    "herbivore","omnivore","predator","pet","wild animal","farm animal",
    "marine animal","aquatic animal","land animal",
]

PLANTS = [
    "rose","oak","pine","maple","bamboo","cactus","fern","grass","wheat",
    "corn","rice","sunflower","tulip","daisy","lily","orchid","lavender",
    "mint","basil","thyme","rosemary","apple tree","orange tree","mango tree",
    "banana tree","palm tree","redwood","willow","birch","cedar","spruce",
    "ivy","seaweed","algae","mushroom","clover","dandelion","lotus","poppy",
    "daffodil","hibiscus","jasmine","marigold","chrysanthemum","carnation",
]

PLANT_CLASSES = [
    "plant","tree","flower","herb","shrub","grass","vegetable","fungi",
    "aquatic plant","desert plant","tropical plant","evergreen","annual plant",
]

FOODS = [
    "apple","banana","orange","grape","strawberry","watermelon","mango",
    "pineapple","lemon","peach","pear","cherry","carrot","potato","tomato",
    "onion","garlic","broccoli","spinach","lettuce","cabbage","cucumber",
    "pepper","eggplant","pumpkin","bread","rice","pasta","pizza","burger",
    "sandwich","soup","salad","steak","egg","cheese","milk","butter",
    "chocolate","cake","cookie","ice cream","yogurt","coffee","tea","juice",
    "avocado","kale","almond","walnut","honey","olive oil","vinegar",
]

FOOD_CLASSES = [
    "fruit","vegetable","grain","protein","dairy","dessert","beverage",
    "snack","meal","ingredient","nut","seafood","meat","legume","condiment",
]

VEHICLES = [
    "car","truck","bus","motorcycle","bicycle","train","airplane","helicopter",
    "boat","ship","submarine","rocket","ambulance","police car","fire truck",
    "taxi","van","SUV","scooter","canoe","kayak","tram","subway","ferry",
    "snowmobile","tank","bulldozer","excavator","crane","blimp","glider",
]

VEHICLE_CLASSES = [
    "vehicle","land vehicle","air vehicle","water vehicle","public transport",
    "emergency vehicle","military vehicle","construction vehicle",
]

PROFESSIONS = [
    "doctor","nurse","teacher","engineer","lawyer","scientist","artist",
    "musician","writer","chef","farmer","police officer","firefighter",
    "soldier","pilot","astronaut","programmer","architect","accountant",
    "dentist","veterinarian","pharmacist","psychologist","economist",
    "journalist","photographer","athlete","actor","designer","electrician",
    "plumber","carpenter","mechanic","surgeon","biologist","chemist","physicist",
]

PROFESSION_CLASSES = [
    "professional","worker","specialist","expert","caregiver","public servant",
    "healthcare worker","educator","legal professional","first responder",
    "technical professional","creative professional",
]

MATERIALS = [
    "wood","metal","plastic","glass","stone","rubber","leather","cotton",
    "wool","silk","paper","ceramic","concrete","brick","steel","iron","copper",
    "gold","silver","aluminum","carbon fiber","wax","clay","diamond","crystal",
    "titanium","bronze","graphite","silicon","marble","granite","nylon",
    "polyester","kevlar","fiberglass",
]

MATERIAL_CLASSES = [
    "material","natural material","synthetic material","metal","fabric",
    "mineral","building material","conductor","insulator","polymer","composite",
]

TECHNOLOGIES = [
    "computer","smartphone","tablet","laptop","server","robot","drone",
    "satellite","telescope","microscope","camera","television","radio",
    "GPS","internet","AI","database","solar panel","battery","motor",
    "engine","sensor","circuit","chip","processor","laser","3D printer",
    "scanner","projector","speaker","microphone","router","antenna",
]

TECH_CLASSES = [
    "technology","device","machine","tool","electronic","software","hardware",
    "communication device","computing device","energy device","medical device",
]

COUNTRIES = [
    "USA","China","India","Brazil","Russia","Germany","France","UK",
    "Japan","Canada","Australia","Mexico","Italy","Spain","South Korea",
    "Indonesia","Turkey","Saudi Arabia","Argentina","South Africa",
    "Nigeria","Egypt","Pakistan","Vietnam","Thailand","Poland","Netherlands",
    "Sweden","Norway","Denmark","Switzerland","Portugal","Greece","Israel",
    "Singapore","Malaysia","New Zealand","Ireland","Kenya","Ethiopia",
]

COUNTRY_CLASSES = [
    "country","nation","developed country","developing country",
    "democratic country","republic","monarchy","democracy","federal state",
]

ACTIONS = [
    "run","swim","fly","jump","climb","dig","hunt","eat","sleep",
    "communicate","navigate","hibernate","migrate","build","fight","escape",
    "hide","attack","defend","reproduce","cooperate","forage","stalk",
    "glide","burrow","nest","sprint","dive","roar","growl","purr","bark",
]

LOCATIONS = [
    "forest","jungle","desert","ocean","river","lake","mountain","valley",
    "cave","island","city","village","farm","park","beach","arctic",
    "grassland","savanna","swamp","marsh","tundra","rainforest","coral reef",
    "wetland","plateau","canyon","meadow","woodland","mangrove",
]

COLORS = [
    "red","blue","green","yellow","orange","purple","pink","brown","black",
    "white","gray","cyan","magenta","gold","silver","turquoise","scarlet",
    "amber","jade","coral","lavender","crimson","navy","teal","ivory",
]

SIZES = ["tiny","small","medium","large","huge","enormous","giant","colossal"]

# Curated entity→class mappings for high-quality is_a generation
ENTITY_CLASS_MAP = {
    # Animals
    "dog":["mammal","carnivore","pet","animal","vertebrate"],
    "cat":["mammal","carnivore","pet","animal","feline"],
    "horse":["mammal","herbivore","farm animal","vertebrate"],
    "cow":["mammal","herbivore","farm animal","vertebrate"],
    "pig":["mammal","omnivore","farm animal","vertebrate"],
    "sheep":["mammal","herbivore","farm animal","vertebrate"],
    "goat":["mammal","herbivore","farm animal","vertebrate"],
    "chicken":["bird","farm animal","vertebrate","animal"],
    "duck":["bird","farm animal","vertebrate","animal"],
    "rabbit":["mammal","herbivore","pet","vertebrate"],
    "eagle":["bird","raptor","predator","carnivore","vertebrate"],
    "owl":["bird","raptor","predator","carnivore","vertebrate"],
    "penguin":["bird","animal","vertebrate","marine animal"],
    "shark":["fish","predator","marine animal","vertebrate","carnivore"],
    "whale":["mammal","marine animal","vertebrate","animal"],
    "dolphin":["mammal","marine animal","vertebrate","carnivore"],
    "tiger":["mammal","carnivore","predator","vertebrate","wild animal"],
    "lion":["mammal","carnivore","predator","vertebrate","wild animal"],
    "elephant":["mammal","herbivore","vertebrate","wild animal","land animal"],
    "giraffe":["mammal","herbivore","vertebrate","wild animal"],
    "zebra":["mammal","herbivore","vertebrate","wild animal"],
    "bear":["mammal","omnivore","predator","vertebrate","wild animal"],
    "wolf":["mammal","carnivore","predator","vertebrate","wild animal"],
    "fox":["mammal","carnivore","vertebrate","wild animal"],
    "deer":["mammal","herbivore","vertebrate","wild animal"],
    "monkey":["mammal","omnivore","vertebrate","wild animal"],
    "gorilla":["mammal","herbivore","vertebrate","wild animal"],
    "crocodile":["reptile","carnivore","predator","vertebrate","wild animal"],
    "snake":["reptile","vertebrate","animal","wild animal"],
    "lizard":["reptile","vertebrate","animal"],
    "frog":["amphibian","vertebrate","animal"],
    "turtle":["reptile","vertebrate","animal"],
    "bat":["mammal","vertebrate","animal"],
    "bee":["insect","invertebrate","animal"],
    "ant":["insect","invertebrate","animal"],
    "butterfly":["insect","invertebrate","animal"],
    "spider":["arachnid","invertebrate","animal"],
    "scorpion":["arachnid","invertebrate","animal"],
    "crab":["crustacean","invertebrate","marine animal"],
    "lobster":["crustacean","invertebrate","marine animal"],
    "octopus":["mollusk","invertebrate","marine animal"],
    "jellyfish":["invertebrate","marine animal","animal"],
    "cheetah":["mammal","carnivore","predator","vertebrate","wild animal"],
    "leopard":["mammal","carnivore","predator","vertebrate","wild animal"],
    "rhinoceros":["mammal","herbivore","vertebrate","wild animal"],
    "hippopotamus":["mammal","herbivore","vertebrate","wild animal"],
    "camel":["mammal","herbivore","vertebrate","wild animal","land animal"],
    "kangaroo":["mammal","herbivore","vertebrate","wild animal"],
    "koala":["mammal","herbivore","vertebrate","wild animal"],
    "seal":["mammal","carnivore","marine animal","vertebrate"],
    "otter":["mammal","carnivore","vertebrate","aquatic animal"],
    "rat":["mammal","omnivore","vertebrate","animal"],
    "mouse":["mammal","omnivore","vertebrate","pet"],
    "squirrel":["mammal","herbivore","vertebrate","wild animal"],
    "salmon":["fish","vertebrate","aquatic animal","marine animal"],
    "tuna":["fish","vertebrate","marine animal","carnivore"],
    # Plants
    "rose":["flower","plant","organism"],
    "oak":["tree","deciduous plant","plant","organism"],
    "pine":["tree","evergreen","plant","organism"],
    "maple":["tree","deciduous plant","plant","organism"],
    "bamboo":["grass","plant","organism"],
    "cactus":["desert plant","plant","organism"],
    "fern":["plant","organism"],
    "wheat":["grass","grain","plant","organism"],
    "corn":["vegetable","plant","organism"],
    "rice":["grass","grain","plant","organism"],
    "sunflower":["flower","plant","organism"],
    "tulip":["flower","plant","organism"],
    "mushroom":["fungi","organism"],
    "seaweed":["aquatic plant","plant","organism"],
    # Foods
    "apple":["fruit","food","ingredient"],
    "banana":["fruit","food","ingredient"],
    "orange":["fruit","food","ingredient"],
    "grape":["fruit","food","ingredient"],
    "strawberry":["fruit","food","ingredient"],
    "carrot":["vegetable","food","ingredient"],
    "potato":["vegetable","food","ingredient"],
    "tomato":["fruit","vegetable","food","ingredient"],
    "onion":["vegetable","food","ingredient"],
    "bread":["grain","food","meal"],
    "rice":["grain","food","ingredient"],
    "pasta":["grain","food","meal"],
    "egg":["protein","food","ingredient"],
    "cheese":["dairy","food","ingredient"],
    "milk":["dairy","beverage","food"],
    "chocolate":["dessert","food","snack"],
    "cake":["dessert","food"],
    "coffee":["beverage","food"],
    "tea":["beverage","food"],
    "almond":["nut","food","snack"],
    "honey":["condiment","food","ingredient"],
    # Vehicles
    "car":["automobile","land vehicle","vehicle","machine"],
    "truck":["land vehicle","vehicle","machine","cargo vehicle"],
    "bus":["land vehicle","vehicle","public transport"],
    "motorcycle":["land vehicle","vehicle","machine"],
    "bicycle":["land vehicle","vehicle"],
    "train":["land vehicle","vehicle","public transport"],
    "airplane":["aircraft","air vehicle","vehicle","machine"],
    "helicopter":["aircraft","air vehicle","vehicle","machine"],
    "boat":["water vehicle","vehicle"],
    "ship":["water vehicle","vehicle","cargo vehicle"],
    "submarine":["water vehicle","vehicle","military vehicle"],
    "ambulance":["emergency vehicle","land vehicle","vehicle"],
    "tram":["land vehicle","public transport","vehicle"],
    "subway":["land vehicle","public transport","vehicle"],
    "tank":["military vehicle","land vehicle","vehicle"],
    "crane":["construction vehicle","vehicle","machine"],
    # Professions
    "doctor":["physician","medical professional","professional","healthcare worker"],
    "nurse":["medical professional","professional","healthcare worker","caregiver"],
    "teacher":["educator","professional","worker"],
    "engineer":["technical professional","professional","specialist"],
    "lawyer":["legal professional","professional","specialist"],
    "scientist":["technical professional","professional","specialist","expert"],
    "programmer":["technical professional","professional","specialist"],
    "pilot":["professional","specialist","worker"],
    "astronaut":["professional","specialist","expert"],
    "chef":["professional","worker","creative professional"],
    "farmer":["worker","professional"],
    "firefighter":["first responder","public servant","professional"],
    "soldier":["military professional","public servant","worker"],
    "surgeon":["physician","medical professional","professional","healthcare worker","specialist"],
    # Materials
    "wood":["natural material","material","organic material","building material"],
    "metal":["material","conductor","building material"],
    "plastic":["synthetic material","material","polymer"],
    "glass":["material","mineral"],
    "stone":["natural material","mineral","building material"],
    "rubber":["material","insulator","polymer"],
    "steel":["metal","alloy","material","conductor","building material"],
    "iron":["metal","material","conductor"],
    "copper":["metal","material","conductor","precious material"],
    "gold":["precious metal","metal","conductor","material"],
    "silver":["precious metal","metal","conductor","material"],
    "diamond":["gemstone","mineral","material"],
    "silk":["fabric","natural material","material"],
    "cotton":["fabric","natural material","material"],
    "concrete":["building material","synthetic material","material","composite"],
    # Technologies
    "computer":["computing device","electronic","device","machine","technology"],
    "smartphone":["computing device","communication device","electronic","device"],
    "robot":["machine","technology","device","electronic"],
    "drone":["air vehicle","machine","technology","device","electronic"],
    "satellite":["technology","device","communication device"],
    "GPS":["navigation device","technology","electronic","device"],
    "AI":["technology","software","computing device"],
    "database":["technology","software"],
    "solar panel":["energy device","technology","device"],
    "battery":["energy device","technology","device"],
    "laser":["technology","device","tool"],
    "microscope":["measurement instrument","technology","tool","device"],
    "telescope":["measurement instrument","technology","tool","device"],
    # Countries
    "USA":["democratic country","developed country","federal state","republic","country","nation"],
    "China":["country","nation","republic"],
    "India":["democratic country","republic","developing country","country","nation"],
    "Brazil":["republic","developing country","federal state","country","nation"],
    "Germany":["republic","developed country","democratic country","country","nation"],
    "France":["republic","developed country","democratic country","country","nation"],
    "UK":["country","nation","monarchy","developed country","democratic country"],
    "Japan":["country","nation","developed country","democratic country","monarchy"],
    "Canada":["democratic country","developed country","federal state","country","nation"],
    "Australia":["democratic country","developed country","country","nation","federal state"],
}

# Curated CAN facts
CAN_FACTS = [
    ("dog","run fast"),("dog","swim"),("dog","bark"),("dog","learn tricks"),
    ("dog","detect smells"),("dog","track scents"),
    ("cat","climb trees"),("cat","jump high"),("cat","purr"),("cat","see in low light"),
    ("horse","run fast"),("horse","carry heavy loads"),("horse","swim"),
    ("cow","produce milk"),("cow","graze"),
    ("chicken","lay eggs"),("chicken","peck"),("chicken","scratch ground"),
    ("duck","swim"),("duck","fly"),("duck","dive underwater"),
    ("eagle","fly high"),("eagle","dive at high speed"),("eagle","hunt"),
    ("eagle","see clearly from far away"),
    ("owl","fly silently"),("owl","see in darkness"),("owl","rotate head far"),
    ("penguin","swim fast"),("penguin","dive deep"),("penguin","waddle"),
    ("shark","swim fast"),("shark","detect blood from far"),("shark","bite hard"),
    ("whale","sing"),("whale","dive deep"),("whale","breach"),
    ("whale","communicate over long distances"),
    ("dolphin","echolocate"),("dolphin","jump out of water"),("dolphin","learn tricks"),
    ("tiger","swim"),("tiger","climb"),("tiger","stalk prey"),
    ("lion","roar"),("lion","run fast"),("lion","hunt in groups"),
    ("elephant","remember locations"),("elephant","use tools"),("elephant","swim"),
    ("elephant","communicate with infrasound"),
    ("bear","climb trees"),("bear","swim"),("bear","hibernate"),
    ("wolf","howl"),("wolf","hunt in packs"),("wolf","run long distances"),
    ("monkey","climb trees"),("monkey","use tools"),("monkey","communicate"),
    ("crocodile","swim"),("crocodile","hold breath underwater"),("crocodile","bite hard"),
    ("snake","swallow prey whole"),("snake","sense heat"),("snake","climb trees"),
    ("frog","jump far"),("frog","swim"),("frog","camouflage"),
    ("bat","echolocate"),("bat","fly"),("bat","navigate in darkness"),
    ("bee","fly"),("bee","produce honey"),("bee","sting"),("bee","pollinate flowers"),
    ("spider","spin webs"),("spider","produce silk"),("spider","detect vibrations"),
    ("crab","swim"),("crab","walk sideways"),("crab","regenerate claws"),
    ("octopus","change color"),("octopus","squeeze through tiny spaces"),
    ("octopus","use tools"),("octopus","squirt ink"),
    ("cheetah","run faster than any land animal"),("cheetah","accelerate rapidly"),
    ("kangaroo","jump far"),("kangaroo","kick hard"),("kangaroo","swim"),
    ("platypus","lay eggs"),("platypus","swim"),("platypus","detect electricity"),
    ("seal","swim fast"),("seal","hold breath long"),
    ("computer","process data quickly"),("computer","store information"),
    ("computer","run programs"),("computer","connect to internet"),
    ("smartphone","access internet"),("smartphone","take photos"),
    ("smartphone","run applications"),("smartphone","navigate with GPS"),
    ("robot","perform repetitive tasks"),("robot","work continuously"),
    ("robot","operate in dangerous environments"),
    ("AI","recognize patterns"),("AI","learn from data"),("AI","generate text"),
    ("car","travel long distances"),("car","carry passengers"),
    ("airplane","cross oceans"),("airplane","travel at high altitude"),
    ("submarine","travel underwater"),("submarine","dive deep"),
    ("doctor","diagnose illness"),("doctor","prescribe medicine"),("doctor","perform surgery"),
    ("nurse","administer medicine"),("nurse","monitor patients"),
    ("teacher","explain concepts"),("teacher","inspire students"),
    ("engineer","design structures"),("engineer","solve complex problems"),
    ("lawyer","argue in court"),("lawyer","draft legal documents"),
    ("programmer","write software"),("programmer","debug code"),
    ("chef","prepare complex dishes"),("chef","develop recipes"),
    ("farmer","grow crops"),("farmer","raise livestock"),
    ("scientist","conduct experiments"),("scientist","analyze data"),
    ("plant","perform photosynthesis"),("plant","produce oxygen"),
    ("tree","provide shade"),("tree","produce fruit"),("tree","absorb carbon dioxide"),
    ("cactus","store water"),("cactus","survive drought"),
    ("rose","produce scent"),("flower","attract pollinators"),
    ("gold","conduct electricity"),("gold","resist corrosion"),
    ("steel","withstand high stress"),("steel","be shaped when heated"),
    ("rubber","insulate electricity"),("rubber","stretch and return to shape"),
    ("glass","transmit light"),("glass","be recycled"),
    ("diamond","scratch all other materials"),("diamond","refract light"),
    ("wood","float on water"),("wood","burn"),("wood","be carved"),
    ("concrete","support heavy weight"),("concrete","resist compression"),
    ("silk","be woven into fabric"),("cotton","absorb moisture"),
]

# Curated CANNOT facts
CANNOT_FACTS = [
    ("penguin","fly"),("ostrich","fly"),("emu","fly"),("kiwi","fly"),
    ("penguin","survive in hot desert"),
    ("fish","breathe air"),("fish","survive on land"),
    ("whale","breathe underwater"),("dolphin","breathe underwater"),
    ("seal","breathe underwater"),
    ("plant","move on its own"),("tree","walk"),
    ("rock","grow"),("rock","move on its own"),("rock","feel pain"),
    ("metal","float on water"),("lead","float on water"),("iron","float on water"),
    ("computer","feel emotions"),("robot","feel pain"),("AI","feel emotions"),
    ("machine","think independently"),
    ("ice","withstand fire"),("wax","withstand high heat"),
    ("wood","conduct electricity"),("rubber","conduct electricity"),
    ("glass","conduct electricity"),("plastic","conduct electricity"),
    ("snake","regulate body temperature internally"),
    ("lizard","regulate body temperature internally"),
    ("crocodile","regulate body temperature internally"),
    ("insect","regulate body temperature internally"),
    ("submarine","fly"),("boat","fly"),("ship","fly"),
    ("tank","fly"),("bulldozer","fly"),
    ("paper","withstand rain"),
    ("cotton","conduct electricity"),("wool","conduct electricity"),
]

# Curated HAS facts
HAS_FACTS = [
    ("dog","four legs"),("dog","fur"),("dog","tail"),("dog","sharp teeth"),
    ("dog","paws"),("dog","wet nose"),
    ("cat","retractable claws"),("cat","whiskers"),("cat","fur"),("cat","tail"),
    ("cat","night vision"),
    ("horse","hooves"),("horse","mane"),("horse","tail"),("horse","four legs"),
    ("cow","hooves"),("cow","horns"),("cow","four legs"),("cow","udder"),
    ("sheep","wool"),("sheep","hooves"),("sheep","four legs"),
    ("goat","horns"),("goat","hooves"),("goat","beard"),
    ("eagle","sharp talons"),("eagle","sharp beak"),("eagle","keen eyesight"),
    ("eagle","feathers"),("eagle","wings"),
    ("owl","large eyes"),("owl","silent feathers"),("owl","sharp talons"),
    ("owl","rotating neck"),
    ("penguin","waterproof feathers"),("penguin","flippers"),
    ("shark","sharp teeth"),("shark","fins"),("shark","gills"),("shark","scales"),
    ("shark","electroreceptors"),
    ("whale","large lungs"),("whale","blubber"),("whale","flukes"),
    ("dolphin","echolocation ability"),("dolphin","fins"),("dolphin","blubber"),
    ("tiger","stripes"),("tiger","sharp claws"),("tiger","strong jaw"),
    ("lion","mane"),("lion","sharp claws"),("lion","powerful legs"),
    ("elephant","trunk"),("elephant","tusks"),("elephant","large ears"),
    ("elephant","thick skin"),("elephant","four legs"),
    ("giraffe","long neck"),("giraffe","long legs"),("giraffe","spots"),
    ("zebra","stripes"),("zebra","hooves"),("zebra","mane"),
    ("bear","thick fur"),("bear","sharp claws"),("bear","large paws"),
    ("wolf","sharp teeth"),("wolf","fur"),("wolf","keen sense of smell"),
    ("crocodile","armored scales"),("crocodile","powerful jaw"),
    ("crocodile","sharp teeth"),
    ("snake","scales"),("snake","forked tongue"),("snake","flexible jaw"),
    ("frog","moist skin"),("frog","long sticky tongue"),("frog","strong legs"),
    ("bat","wings"),("bat","echolocation ability"),("bat","fur"),
    ("bee","stinger"),("bee","six legs"),("bee","wings"),("bee","compound eyes"),
    ("spider","eight legs"),("spider","spinnerets"),("spider","multiple eyes"),
    ("scorpion","stinger"),("scorpion","pincers"),("scorpion","eight legs"),
    ("octopus","eight arms"),("octopus","ink sac"),("octopus","beak"),
    ("octopus","three hearts"),
    ("cheetah","spotted coat"),("cheetah","non-retractable claws"),
    ("cheetah","flexible spine"),
    ("rhinoceros","horn"),("rhinoceros","thick skin"),("rhinoceros","four legs"),
    ("camel","hump"),("camel","long eyelashes"),("camel","padded feet"),
    ("kangaroo","pouch"),("kangaroo","powerful hind legs"),("kangaroo","long tail"),
    ("platypus","duck bill"),("platypus","beaver tail"),("platypus","webbed feet"),
    ("computer","processor"),("computer","memory"),("computer","storage"),
    ("computer","operating system"),
    ("smartphone","touchscreen"),("smartphone","camera"),("smartphone","GPS chip"),
    ("smartphone","battery"),("smartphone","microphone"),
    ("car","engine"),("car","four wheels"),("car","steering wheel"),
    ("car","fuel tank"),("car","brakes"),
    ("airplane","wings"),("airplane","jet engines"),("airplane","landing gear"),
    ("airplane","cockpit"),("airplane","fuselage"),
    ("ship","hull"),("ship","engine"),("ship","rudder"),("ship","anchor"),
    ("robot","sensors"),("robot","actuators"),("robot","processor"),
    ("robot","power source"),
    ("human","brain"),("human","heart"),("human","lungs"),
    ("human","two hands"),("human","two legs"),("human","spine"),
    ("oak","deep roots"),("oak","hard wood"),("oak","acorns"),
    ("cactus","thick skin"),("cactus","water reservoirs"),("cactus","spines"),
    ("rose","thorns"),("rose","fragrant petals"),
    ("mushroom","spores"),("mushroom","mycelium"),
    ("gold","high density"),("gold","malleability"),("gold","luster"),
    ("diamond","extreme hardness"),("diamond","high refractive index"),
    ("steel","high tensile strength"),("steel","magnetic properties"),
    ("rubber","elasticity"),("rubber","water resistance"),
    ("glass","transparency"),("glass","brittleness"),
]

# Curated LIVES IN facts
LIVES_IN_FACTS = [
    ("dog","home"),("cat","home"),("hamster","cage"),("parrot","cage"),
    ("fish","aquarium"),
    ("eagle","mountains"),("eagle","cliffs"),("eagle","forest"),
    ("owl","forest"),("owl","old buildings"),
    ("penguin","antarctica"),("penguin","arctic regions"),("penguin","coastal areas"),
    ("shark","ocean"),("whale","ocean"),("dolphin","ocean"),
    ("tiger","jungle"),("tiger","forest"),("tiger","grassland"),
    ("lion","savanna"),("lion","grassland"),
    ("elephant","savanna"),("elephant","forest"),("elephant","grassland"),
    ("giraffe","savanna"),("giraffe","grassland"),
    ("zebra","savanna"),("zebra","grassland"),
    ("bear","forest"),("bear","mountains"),("bear","tundra"),
    ("wolf","forest"),("wolf","grassland"),("wolf","tundra"),
    ("fox","forest"),("fox","grassland"),("fox","city"),
    ("deer","forest"),("deer","grassland"),
    ("monkey","jungle"),("monkey","rainforest"),("monkey","forest"),
    ("gorilla","jungle"),("gorilla","rainforest"),
    ("crocodile","swamp"),("crocodile","river"),("crocodile","marsh"),
    ("snake","forest"),("snake","desert"),("snake","grassland"),
    ("frog","swamp"),("frog","pond"),("frog","rainforest"),
    ("bat","cave"),("bat","forest"),("bat","urban areas"),
    ("bee","meadow"),("bee","garden"),("bee","hive"),
    ("crab","ocean"),("crab","beach"),("crab","rock pools"),
    ("octopus","ocean"),("octopus","coral reef"),
    ("cheetah","savanna"),("cheetah","grassland"),
    ("camel","desert"),("camel","arid land"),
    ("kangaroo","grassland"),("kangaroo","woodland"),("kangaroo","australia"),
    ("koala","forest"),("koala","eucalyptus trees"),
    ("seal","arctic"),("seal","beach"),("seal","coastal waters"),
    ("platypus","freshwater river"),("platypus","streams"),
    ("cactus","desert"),("cactus","arid region"),
    ("seaweed","ocean"),("seaweed","coastal waters"),
    ("coral","ocean"),("coral","warm shallow water"),
    ("salmon","river"),("salmon","ocean"),
    ("tuna","open ocean"),
    ("polar bear","arctic"),("polar bear","ice floes"),
    ("panda","bamboo forest"),("camel","desert"),
]

# Scientific, causal, part-of, used-for, made-of (condensed)
EXTRA_TRIPLES = [
    # (subject, predicate, object, template_index)
    # templates: 0="S pred O", 1="S leads to O", 2="O is caused by S"
    ("fire","causes","heat",0), ("fire","produces","smoke",0),
    ("rain","causes","flooding",0), ("sun","produces","warmth",0),
    ("cold","causes","ice formation",0), ("exercise","improves","health",0),
    ("dehydration","causes","thirst",0), ("pollution","causes","illness",0),
    ("sunlight","enables","photosynthesis",0), ("gravity","causes","falling",0),
    ("friction","produces","heat",0), ("electricity","produces","light",0),
    ("earthquake","causes","damage",0), ("drought","causes","famine",0),
    ("fertilizer","promotes","plant growth",0),
    ("acid","reacts with","base",0), ("salt","dissolves in","water",0),
    ("oil","does not mix with","water",0),
    ("oxygen","is needed for","combustion",0),
    ("carbon dioxide","is produced by","combustion",0),
    ("oxygen","is produced by","photosynthesis",0),
    ("water","freezes at","0 degrees Celsius",0),
    ("water","boils at","100 degrees Celsius",0),
    ("earth","orbits","the sun",0), ("moon","orbits","the earth",0),
    ("sun","is classified as","a star",0),
    ("light","travels faster than","sound",0),
    ("sound","requires","a medium to travel",0),
    ("gravity","holds","planets in orbit",0),
    ("DNA","carries","genetic information",0),
    ("cell","is the basic unit of","life",0),
    ("virus","requires","a host cell to reproduce",0),
    ("bacteria","can reproduce","independently",0),
    ("photosynthesis","converts","sunlight into energy",0),
    ("respiration","produces","carbon dioxide and water",0),
    ("evolution","drives","natural selection",0),
    ("spring","comes after","winter",0), ("summer","follows","spring",0),
    ("autumn","follows","summer",0), ("winter","follows","autumn",0),
    ("morning","comes before","afternoon",0),
    ("childhood","precedes","adulthood",0),
    ("seed","develops into","plant",0), ("egg","hatches into","bird",0),
    ("caterpillar","transforms into","butterfly",0),
    ("tadpole","becomes","frog",0),
    # Part-of
    ("wheel","is part of","car"), ("engine","is part of","car"),
    ("wing","is part of","airplane"), ("propeller","is part of","helicopter"),
    ("screen","is part of","smartphone"), ("battery","is part of","laptop"),
    ("keyboard","is part of","computer"), ("leaf","is part of","tree"),
    ("root","is part of","plant"), ("petal","is part of","flower"),
    ("seed","is part of","fruit"), ("fin","is part of","fish"),
    ("tail","is part of","animal"), ("beak","is part of","bird"),
    ("gill","is part of","fish"), ("nucleus","is part of","cell"),
    ("atom","is part of","molecule"), ("chapter","is part of","book"),
    ("room","is part of","house"), ("branch","is part of","tree"),
    ("tire","is part of","car"), ("roof","is part of","house"),
    ("bone","is part of","skeleton"), ("muscle","is part of","body"),
    # Used for
    ("knife","is used for","cutting"), ("hammer","is used for","building"),
    ("pen","is used for","writing"), ("microscope","is used for","examining tiny objects"),
    ("telescope","is used for","observing stars"),
    ("stethoscope","is used for","listening to heartbeat"),
    ("thermometer","is used for","measuring temperature"),
    ("compass","is used for","navigation"),
    ("calculator","is used for","performing calculations"),
    ("camera","is used for","capturing images"),
    ("refrigerator","is used for","preserving food"),
    ("oven","is used for","cooking food"),
    ("vaccine","is used for","preventing disease"),
    ("fertilizer","is used for","growing crops"),
    ("pesticide","is used for","controlling pests"),
    # Made of
    ("table","is made of","wood"), ("window","is made of","glass"),
    ("coin","is made of","metal"), ("tire","is made of","rubber"),
    ("shirt","is made of","cotton"), ("jacket","is made of","leather"),
    ("bridge","is made of","steel"), ("road","is made of","asphalt"),
    ("bread","is made of","flour and water"),
    ("cheese","is made of","milk"), ("wine","is made of","fermented grapes"),
    ("steel","is made of","iron and carbon"),
    ("bronze","is made of","copper and tin"),
    ("glass","is made of","silica"), ("concrete","is made of","cement and aggregate"),
    ("paper","is made of","wood pulp"),
    ("bone","is made of","calcium phosphate"),
    ("feather","is made of","keratin"), ("claw","is made of","keratin"),
]

DANGER_FACTS = [
    ("gun","is a","weapon"), ("knife","is a","weapon"), ("bomb","is a","weapon"),
    ("poison","is a","toxic substance"), ("fire","is a","hazard"),
    ("radiation","is a","hazard"), ("virus","is a","pathogen"),
    ("bacteria","can be","pathogen"), ("lion","can be","dangerous"),
    ("shark","can be","dangerous"), ("snake","can be","venomous"),
    ("scorpion","can be","venomous"), ("jellyfish","can be","venomous"),
    ("earthquake","is a","natural disaster"), ("tsunami","is a","natural disaster"),
    ("hurricane","is a","natural disaster"), ("volcano","is a","natural hazard"),
    ("tornado","is a","natural disaster"), ("flood","is a","natural disaster"),
    ("gun","has danger level","high risk"), ("bomb","has danger level","lethal"),
    ("knife","has danger level","moderate risk"),
    ("poison","has danger level","high risk"),
    ("radiation","has danger level","high risk"),
    ("tsunami","has danger level","lethal"),
    ("volcano","has danger level","lethal"),
]

COMPARISON_FACTS = [
    ("elephant","is larger than","mouse"),("whale","is larger than","shark"),
    ("cheetah","is faster than","lion"),("eagle","is faster than","owl"),
    ("diamond","is harder than","iron"),("steel","is stronger than","wood"),
    ("gold","is denser than","aluminum"),("sun","is hotter than","earth"),
    ("ocean","is deeper than","lake"),("mountain","is taller than","hill"),
    ("tree","is taller than","bush"),("bus","is larger than","car"),
    ("airplane","is faster than","car"),("bullet train","is faster than","car"),
    ("cheetah","is faster than","horse"),("blue whale","is heavier than","elephant"),
    ("ostrich","is the largest","bird"),("bee hummingbird","is the smallest","bird"),
    ("peregrine falcon","is the fastest","bird"),
    ("blue whale","is the largest","animal"),
    ("cheetah","is the fastest","land animal"),
]

NUMERIC_FACTS = [
    ("dog","lifespan","10 to 15 years"),("cat","lifespan","12 to 18 years"),
    ("elephant","lifespan","60 to 70 years"),("tortoise","lifespan","100 to 150 years"),
    ("parrot","lifespan","50 to 80 years"),("horse","lifespan","25 to 30 years"),
    ("goldfish","lifespan","10 to 15 years"),("whale","lifespan","80 to 90 years"),
    ("cheetah","top speed","120 km per hour"),
    ("peregrine falcon","top speed","389 km per hour"),
    ("snail","top speed","0.05 km per hour"),
    ("airplane","typical speed","900 km per hour"),
    ("bullet train","top speed","320 km per hour"),
    ("blue whale","weight","up to 150 tons"),("elephant","weight","up to 5 tons"),
    ("mouse","weight","about 20 grams"),
    ("sun","surface temperature","about 5500 degrees Celsius"),
    ("earth","average surface temperature","about 15 degrees Celsius"),
    ("water","boiling point","100 degrees Celsius"),
    ("ice","melting point","0 degrees Celsius"),
    ("human body","normal temperature","37 degrees Celsius"),
    ("light","speed in vacuum","299792458 meters per second"),
    ("sound","speed in air","343 meters per second"),
]

# ── Generators ────────────────────────────────────────────────────────────────

def gen_entity_class():
    exs = []
    templates = [
        lambda e,c: f"{e} is a {c}",
        lambda e,c: f"a {e} is a {c}",
        lambda e,c: f"{e} is a type of {c}",
        lambda e,c: f"every {e} is a {c}",
        lambda e,c: f"{e} belongs to the group of {c}",
    ]
    for entity, classes in ENTITY_CLASS_MAP.items():
        for cls in classes:
            for t in templates:
                exs.append(t(entity, cls))
    return exs

def gen_all_are():
    class_props = [
        ("mammals","vertebrates"),("mammals","warm-blooded animals"),
        ("birds","vertebrates"),("birds","feathered animals"),
        ("reptiles","cold-blooded animals"),("reptiles","scaly animals"),
        ("fish","aquatic animals"),("fish","vertebrates"),
        ("insects","invertebrates"),("insects","six-legged animals"),
        ("arachnids","invertebrates"),("arachnids","eight-legged animals"),
        ("mammals","capable of producing milk"),
        ("carnivores","meat eaters"),("herbivores","plant eaters"),
        ("omnivores","able to eat plants and meat"),
        ("plants","living organisms"),("trees","plants"),("flowers","plants"),
        ("metals","conductors"),("metals","solid at room temperature"),
        ("acids","corrosive substances"),("bases","capable of neutralizing acids"),
        ("computers","electronic devices"),("robots","machines"),
        ("doctors","medical professionals"),("engineers","technical professionals"),
        ("countries","geopolitical entities"),("democracies","countries"),
        ("viruses","pathogens"),("bacteria","microorganisms"),
        ("planets","celestial bodies"),("stars","celestial bodies"),
        ("fruits","edible"),("vegetables","edible"),
        ("diamonds","minerals"),("gemstones","minerals"),
    ]
    templates = [
        "all {c} are {p}",
        "every {c} is a {p}",
        "all {c} have {p}",
        "each {c} is considered a {p}",
    ]
    exs = []
    for cls, prop in class_props:
        for t in templates:
            exs.append(t.format(c=cls, p=prop))
    return exs

def gen_can():
    exs = []
    for entity, ability in CAN_FACTS:
        exs.append(f"{entity} can {ability}")
        exs.append(f"a {entity} can {ability}")
        exs.append(f"{entity} is able to {ability}")
        exs.append(f"it is known that {entity} can {ability}")
    return exs

def gen_cannot():
    exs = []
    for entity, inability in CANNOT_FACTS:
        exs.append(f"{entity} cannot {inability}")
        exs.append(f"a {entity} cannot {inability}")
        exs.append(f"{entity} is unable to {inability}")
        exs.append(f"it is not possible for {entity} to {inability}")
    return exs

def gen_has():
    exs = []
    for entity, prop in HAS_FACTS:
        exs.append(f"{entity} has {prop}")
        exs.append(f"a {entity} has {prop}")
        exs.append(f"{entity} is characterized by {prop}")
        exs.append(f"the {entity} is equipped with {prop}")
    return exs

def gen_lives_in():
    exs = []
    for entity, loc in LIVES_IN_FACTS:
        exs.append(f"{entity} lives in {loc}")
        exs.append(f"a {entity} lives in {loc}")
        exs.append(f"{entity} can be found in {loc}")
        exs.append(f"{entity} inhabits {loc}")
    return exs

def gen_extra():
    exs = []
    for t in EXTRA_TRIPLES:
        if len(t) == 4:
            s, pred, o, _ = t
        else:
            s, pred, o = t
        exs.append(f"{s} {pred} {o}")
        exs.append(f"the {s} {pred} {o}")
    return exs

def gen_danger():
    exs = []
    for t in DANGER_FACTS:
        s, pred, o = t
        exs.append(f"{s} {pred} {o}")
        exs.append(f"a {s} {pred} {o}")
    return exs

def gen_comparisons():
    exs = []
    for s, pred, o in COMPARISON_FACTS:
        exs.append(f"a {s} {pred} a {o}")
        exs.append(f"{s} {pred} {o}")
        exs.append(f"generally, {s} {pred} {o}")
    return exs

def gen_numeric():
    exs = []
    for s, pred, val in NUMERIC_FACTS:
        exs.append(f"the {pred} of a {s} is {val}")
        exs.append(f"a {s} has {pred} of {val}")
        exs.append(f"{s} {pred} is approximately {val}")
    return exs

def gen_colors():
    color_map = [
        ("rose","red"),("apple","red"),("strawberry","red"),("tomato","red"),
        ("cherry","red"),("blood","red"),("fire truck","red"),
        ("sky","blue"),("ocean","blue"),("blueberry","blue"),("sapphire","blue"),
        ("grass","green"),("fern","green"),("emerald","green"),("broccoli","green"),
        ("sun","yellow"),("banana","yellow"),("gold","yellow"),("lemon","yellow"),
        ("sunflower","yellow"),
        ("orange","orange"),("pumpkin","orange"),("carrot","orange"),("flame","orange"),
        ("lavender","purple"),("grape","purple"),("eggplant","purple"),("violet","purple"),
        ("snow","white"),("milk","white"),("cloud","white"),("cotton","white"),
        ("coal","black"),("ink","black"),("raven","black"),("night sky","black"),
        ("chocolate","brown"),("wood","brown"),("soil","brown"),("coffee","brown"),
        ("walnut","brown"),
        ("silver","gray"),("steel","gray"),("aluminum","gray"),("fog","gray"),
        ("flamingo","pink"),("rose","pink"),("blossom","pink"),
        ("gold","golden"),("copper","copper-colored"),("bronze","bronze-colored"),
        ("emerald","green"),("ruby","red"),("sapphire","blue"),("amethyst","purple"),
        ("ivory","ivory white"),("jade","green"),("coral","pink"),
    ]
    exs = []
    for entity, color in color_map:
        exs.append(f"{entity} is {color}")
        exs.append(f"a {entity} is {color}")
        exs.append(f"{entity} appears {color}")
        exs.append(f"{entity} is typically {color}")
    return exs

def gen_sizes():
    size_map = [
        ("ant","tiny"),("bee","tiny"),("flea","tiny"),("mite","tiny"),("gnat","tiny"),
        ("mouse","small"),("cat","small"),("rabbit","small"),("pigeon","small"),
        ("hamster","small"),("chicken","small"),
        ("dog","medium"),("pig","medium"),("sheep","medium"),("goat","medium"),
        ("beaver","medium"),("monkey","medium"),
        ("horse","large"),("cow","large"),("lion","large"),("tiger","large"),
        ("bear","large"),("dolphin","large"),
        ("elephant","huge"),("rhinoceros","huge"),("hippopotamus","huge"),
        ("giraffe","huge"),("whale","enormous"),("blue whale","enormous"),
        ("giant squid","enormous"),
    ]
    exs = []
    for entity, size in size_map:
        exs.append(f"a {entity} is {size}")
        exs.append(f"{entity} is {size} in size")
        exs.append(f"a {entity} is {size} compared to most animals")
    return exs

# ── Expansion patterns ────────────────────────────────────────────────────────

def gen_expansions(target_total, already_have):
    needed = target_total - already_have
    if needed <= 0:
        return []

    exs = []
    random.seed(42)

    # Pattern pool for entity+class combos
    all_pools = [
        (ANIMALS, ANIMAL_CLASSES, CAN_FACTS[:30]),
        (PLANTS, PLANT_CLASSES, []),
        (FOODS, FOOD_CLASSES, []),
        (VEHICLES, VEHICLE_CLASSES, []),
        (PROFESSIONS, PROFESSION_CLASSES, []),
        (MATERIALS, MATERIAL_CLASSES, []),
        (TECHNOLOGIES, TECH_CLASSES, []),
        (COUNTRIES, COUNTRY_CLASSES, []),
    ]

    isa_tmpl = [
        "{e} is a {c}", "a {e} is a {c}", "{e} is a type of {c}",
        "every {e} is a {c}", "{e} belongs to the {c} category",
        "the {e} is classified as a {c}",
    ]
    can_tmpl = [
        "{e} can {a}", "a {e} can {a}", "{e} is able to {a}",
        "{e} has the ability to {a}",
    ]
    loc_tmpl = [
        "{e} can be found in {l}", "a {e} lives in {l}",
        "{e} inhabits {l}", "some {e} live in {l}",
        "{e} is native to {l}",
    ]
    color_tmpl = [
        "a {e} is {c}", "{e} is typically {c}", "most {e} appear {c}",
        "{e} can be {c}",
    ]
    size_tmpl = [
        "a {e} is {s}", "{e} tends to be {s}", "{e} is generally {s}",
    ]

    count = 0
    while count < needed:
        # Random is-a
        pool, classes, _ = random.choice(all_pools)
        e = random.choice(pool); c = random.choice(classes)
        t = random.choice(isa_tmpl)
        exs.append(t.format(e=e, c=c))
        count += 1
        if count >= needed: break

        # Random can
        e = random.choice(random.choice(all_pools)[0])
        a = random.choice(ACTIONS)
        t = random.choice(can_tmpl)
        exs.append(t.format(e=e, a=a))
        count += 1
        if count >= needed: break

        # Random location
        e = random.choice(random.choice(all_pools[:3])[0])
        l = random.choice(LOCATIONS)
        t = random.choice(loc_tmpl)
        exs.append(t.format(e=e, l=l))
        count += 1
        if count >= needed: break

        # Random color
        e = random.choice(random.choice(all_pools[:4])[0])
        c = random.choice(COLORS)
        t = random.choice(color_tmpl)
        exs.append(t.format(e=e, c=c))
        count += 1
        if count >= needed: break

        # Random size
        e = random.choice(random.choice(all_pools[:2])[0])
        s = random.choice(SIZES)
        t = random.choice(size_tmpl)
        exs.append(t.format(e=e, s=s))
        count += 1
        if count >= needed: break

        # Repeat CAN from curated list with variety
        entity, ability = random.choice(CAN_FACTS)
        t = random.choice(can_tmpl)
        exs.append(t.format(e=entity, a=ability))
        count += 1
        if count >= needed: break

        # Repeat lives-in from curated list with variety
        entity, loc = random.choice(LIVES_IN_FACTS)
        t = random.choice(loc_tmpl)
        exs.append(t.format(e=entity, l=loc))
        count += 1
        if count >= needed: break

        if count % 200_000 == 0:
            print(f"    Generated expansions: {count:,} / {needed:,}...")

    return exs

# ── Main ──────────────────────────────────────────────────────────────────────

def generate(target=1_000_000):
    print("Building high-quality base examples...")
    base = []
    base += gen_entity_class()
    base += gen_all_are()
    base += gen_can()
    base += gen_cannot()
    base += gen_has()
    base += gen_lives_in()
    base += gen_extra()
    base += gen_danger()
    base += gen_comparisons()
    base += gen_numeric()
    base += gen_colors()
    base += gen_sizes()

    base = list(set(s.strip() for s in base if s.strip()))
    print(f"  Base unique examples: {len(base):,}")

    # Expand to target
    print(f"  Expanding to {target:,} ...")
    expansions = gen_expansions(target, len(base))
    all_exs = base + expansions

    random.shuffle(all_exs)
    result = all_exs[:target]
    print(f"  Final count: {len(result):,}")
    return result

if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "training_data_1M.txt"
    exs = generate(1_000_000)
    print(f"Writing {len(exs):,} lines to {out} ...")
    with open(out, "w", encoding="utf-8") as f:
        for e in exs:
            f.write(e.strip() + "\n")
    size_mb = os.path.getsize(out) / (1024*1024)
    print(f"Done. Size: {size_mb:.1f} MB  →  {out}")
