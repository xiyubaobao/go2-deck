import sys
from ui.main_window import MainWindow
from ui.theme import create_application


def main():
    app = create_application(sys.argv)
    window = MainWindow()
    window.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
