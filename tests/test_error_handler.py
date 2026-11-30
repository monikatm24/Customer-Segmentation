
"""Tests for centralized error handling."""

from unittest.mock import Mock

import pytest

from src import error_handler


@pytest.fixture
def mock_st(monkeypatch):

    mock = Mock()

    mock.button.return_value = False

    monkeypatch.setattr(error_handler, "st", mock)

    return mock


def test_successful_page(mock_st):

    page = Mock()

    assert error_handler.render_page_safely(
        page, "Dashboard"
    ) is True

    page.assert_called_once()

    mock_st.error.assert_not_called()


def test_failed_page(mock_st):

    page = Mock(side_effect=ValueError("Failure"))

    assert error_handler.render_page_safely(
        page, "Dashboard"
    ) is False

    mock_st.error.assert_called_once()


def test_sensitive_error_not_displayed(mock_st):

    page = Mock(
        side_effect=RuntimeError("Private customer data")
    )

    error_handler.render_page_safely(
        page, "Dashboard"
    )

    assert "Private customer data" not in str(
        mock_st.error.call_args
    )


def test_retry_page(mock_st):

    mock_st.button.return_value = True

    page = Mock(side_effect=RuntimeError("Failure"))

    error_handler.render_page_safely(
        page, "Dashboard"
    )

    mock_st.rerun.assert_called_once()


def test_error_logging(mock_st, caplog):

    page = Mock(side_effect=ValueError("Failure"))

    error_handler.render_page_safely(
        page, "Dashboard"
    )

    assert "Dashboard" in caplog.text

    assert "ValueError" in caplog.text


def test_control_flow_not_swallowed(mock_st):

    class ControlFlow(BaseException):
        pass

    page = Mock(side_effect=ControlFlow())

    with pytest.raises(ControlFlow):

        error_handler.render_page_safely(
            page, "Dashboard"
        )
