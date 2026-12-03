from common import clean_address, clean_name, fix_number


def test_clean_name():
    assert clean_name("Café Roma Inc.") == "CAFE ROMA"
    assert clean_name("A&W Food Services Co. Ltd") == "A AND W FOOD SERVICES"
    assert clean_name(None) == ""


def test_clean_address_examples():
    for s in ["123 Queen St W Unit 2", "123 QUEEN STREET WEST", "123 Queen St. W., #5"]:
        assert clean_address(s) == "123 QUEEN ST W"


def test_clean_address_edge_cases():
    assert clean_address("35 OAK ST, #304") == "35 OAK ST"
    assert clean_address("1530 ALBION RD, T59") == "1530 ALBION RD"
    assert clean_address("1871 O'Connor Dr None M4A 1X1") == "1871 OCONNOR DR"
    assert clean_address("25 THE WEST MALL") == "25 THE WEST MALL"   # WEST is part of the name
    assert clean_address("100 AVENUE RD") == "100 AVENUE RD"         # AVENUE is the name
    assert clean_address("10 KING STREET EAST") == "10 KING ST E"


def test_fix_number():
    assert fix_number("325B QUEEN ST W") == "325 QUEEN ST W"
    assert fix_number("1060-62 BLOOR ST W") == "1060 BLOOR ST W"
    assert fix_number("100 KING ST W") is None
