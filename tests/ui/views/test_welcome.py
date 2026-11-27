"""Tests for the welcome view."""
from src.core.config import AppConfig


class TestWelcomePage:
    def test_shows_the_two_primary_actions(self, qapp):
        from src.ui.views.welcome import WelcomePage

        page = WelcomePage(AppConfig())
        assert page.btn_new.text() == "新建项目"
        assert page.btn_open.text() == "打开项目"

    def test_empty_recent_list_shows_a_placeholder(self, qapp):
        from src.ui.views.welcome import WelcomePage

        page = WelcomePage(AppConfig())
        labels = [
            page._recent_layout.itemAt(i).widget().text()
            for i in range(page._recent_layout.count())
        ]
        assert "还没有最近的项目" in labels

    def test_recent_projects_are_listed(self, qapp):
        from src.ui.views.welcome import WelcomePage

        config = AppConfig()
        config.recent_projects = [r"C:\work\my_project"]
        page = WelcomePage(config)
        assert page._recent_layout.count() == 1

    def test_recent_projects_are_rebuilt_on_refresh(self, qapp):
        from src.ui.views.welcome import WelcomePage

        config = AppConfig()
        page = WelcomePage(config)
        assert page._recent_layout.count() == 1  # the placeholder

        config.recent_projects = [r"C:\work\a", r"C:\work\b"]
        page.refresh()
        assert page._recent_layout.count() == 2

    def test_clicking_a_recent_project_emits_its_path(self, qapp):
        from src.ui.views.welcome import WelcomePage

        config = AppConfig()
        config.recent_projects = [r"C:\work\my_project"]
        page = WelcomePage(config)

        received = []
        page.open_requested.connect(received.append)

        button = page._recent_layout.itemAt(0).widget()
        button.click()

        assert received == [r"C:\work\my_project"]
