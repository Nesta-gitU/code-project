
import json

def create_text_field(row):
    dictionary = json.loads(row["itemMetadata"])
    
    name = dictionary["name"]
    category_name = dictionary["category_name"]

    if category_name != "":
        category_text = "Categoria: " + category_name + "."
    else:
        category_text = ""

    description = dictionary["description"]
    if description != "":
        destription_text = "\nDescrição: " + description + "."
    else:
        destription_text = ""

    #print(dictionary.keys()) dict_keys(['category_name', 'description', 'images', 'lacFree', 'name', 'organic', 'price', 'tags', 'taxonomy', 'vegan'])
    if dictionary["vegan"]:
        vegan = "vegan"
    else:
        vegan = ""
    
    if dictionary["lacFree"]:
        lacFree = "lactose free"
    else:
        lacFree = ""
    
    if dictionary["organic"]:
        organic = "organic"
    else:
        organic = ""
    
    attribute_text = ", ".join([vegan, lacFree, organic])
    attribute_text = attribute_text.strip(", ")
    if attribute_text != "":
        attribute_text = "\nAtributos: " + attribute_text + "."
    

    # taxonomy
    t1 = dictionary["taxonomy"]["l0"]
    t2 = dictionary["taxonomy"]["l1"]
    t3 = dictionary["taxonomy"]["l2"]
    if t3 == "OUTROS":
        t3 = ""
        taxonomy_text = f"\nTaxonomia: {t1} > {t2}"
    else:
        taxonomy_text = f"\nTaxonomia: {t1} > {t2} > {t3}"

        
    #f"{name}. Categoria: {category_name}. \nTaxonomia: {taxonomy_text}. \nDescrição: {destription}. \nAtributos: {attribute_text}."
    return f"{name}. {category_text} {taxonomy_text} {destription_text} {attribute_text}"