import pytest
# (2) #import the main function
from main import *
@pytest.mark.order(1)
def test_hello_world(capsys):
    hello_world()


# (2) run main.hello_world() function
#  check if printing on the terminal by using assert  capsys.readouterr().out.strip() is equal to  "hello world!" using ==
    captured = capsys.readouterr()
    assert (captured.out.strip() == "hello world!")
# ------------------------- DO THIS ONLY AFTER STAGE (4)------------------------------------------------
# (5)change the code such that you will get 100 in your grade!
# ------------------------- DO THIS ONLY AFTER STAGE (4)------------------------------------------------


pass
