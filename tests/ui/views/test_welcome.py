"""Tests for the welcome view."""
from PyQt5.QtCore import Qt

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


class TestTheRecentListScrolls:
    """The list is not capped any more, so it has to scroll."""

    def test_the_list_lives_in_a_scroll_area(self, qapp):
        from src.ui.views.welcome import WelcomePage

        page = WelcomePage(AppConfig())
        assert page._recent_scroll.widget() is page.recent_list

    def test_the_scroll_area_resizes_with_the_panel(self, qapp):
        from src.ui.views.welcome import WelcomePage

        page = WelcomePage(AppConfig())
        assert page._recent_scroll.widgetResizable() is True

    def test_the_list_is_top_aligned(self, qapp):
        from src.ui.views.welcome import WelcomePage

        page = WelcomePage(AppConfig())
        assert page._recent_layout.alignment() == Qt.AlignTop

    def test_many_entries_all_get_a_button(self, qapp):
        from src.ui.views.welcome import WelcomePage

        config = AppConfig()
        config.recent_projects = [rf"C:\work\proj{i}" for i in range(40)]
        page = WelcomePage(config)

        assert len(page.recent_buttons()) == 40


class TestAMissingProjectIsFlagged:
    """An entry whose folder is gone must say so."""

    def test_an_existing_project_is_not_flagged(self, qapp, tmp_path):
        from src.ui.views.welcome import WelcomePage

        project = tmp_path / "here"
        project.mkdir()

        config = AppConfig()
        config.recent_projects = [str(project)]
        page = WelcomePage(config)

        button = page.recent_buttons()[0]
        assert "不存在" not in button.text()

    def test_a_missing_project_is_flagged(self, qapp, tmp_path):
        from src.ui.views.welcome import WelcomePage

        config = AppConfig()
        config.recent_projects = [str(tmp_path / "gone")]
        page = WelcomePage(config)

        button = page.recent_buttons()[0]
        assert "不存在" in button.text()
        assert "不存在" in button.toolTip()

    def test_a_missing_project_still_lists_the_name(self, qapp, tmp_path):
        from src.ui.views.welcome import WelcomePage

        config = AppConfig()
        config.recent_projects = [str(tmp_path / "gone")]
        page = WelcomePage(config)

        assert "gone" in page.recent_buttons()[0].text()
