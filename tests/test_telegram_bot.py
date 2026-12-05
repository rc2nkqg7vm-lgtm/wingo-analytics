"""Tests for Telegram Bot Interactive Service and Alert Dispatcher."""

from unittest.mock import patch
from services.alert_dispatcher import AlertDispatcher, SniperAlertPayload, DEFAULT_BOT_TOKEN
from services.telegram_bot import TelegramBotService, get_telegram_bot_service


def test_telegram_bot_service_singleton():
    s1 = get_telegram_bot_service()
    s2 = TelegramBotService.get_instance()
    assert s1 is s2
    assert s1.bot_token == DEFAULT_BOT_TOKEN


def test_telegram_bot_handle_start_subscribes():
    bot = TelegramBotService()
    test_chat_id = "999888777"

    with patch.object(AlertDispatcher, "add_extra_chat", return_value=True) as mock_add, \
         patch.object(bot, "_send_message", return_value=True) as mock_send, \
         patch.object(bot, "send_current_signal", return_value=True) as mock_sig:

        update = {
            "update_id": 12345,
            "message": {
                "chat": {"id": test_chat_id, "type": "private"},
                "from": {"first_name": "TestTrader"},
                "text": "/start",
            }
        }
        bot.handle_update(update)

        mock_add.assert_called_with(test_chat_id)
        assert mock_send.called
        assert "Welcome to WinGo Analytics" in mock_send.call_args[0][1]
        mock_sig.assert_called_with(test_chat_id)


def test_telegram_bot_handle_signal():
    bot = TelegramBotService()
    test_chat_id = "999888777"

    with patch.object(bot, "send_current_signal", return_value=True) as mock_sig:
        update = {
            "update_id": 12346,
            "message": {
                "chat": {"id": test_chat_id, "type": "private"},
                "from": {"first_name": "TestTrader"},
                "text": "/signal",
            }
        }
        bot.handle_update(update)
        mock_sig.assert_called_with(test_chat_id)


def test_telegram_bot_handle_off_and_on():
    bot = TelegramBotService()
    test_chat_id = "999888777"

    with patch.object(AlertDispatcher, "remove_extra_chat", return_value=True) as mock_rm, \
         patch.object(bot, "_send_message", return_value=True) as mock_send:

        update_off = {
            "update_id": 12347,
            "message": {
                "chat": {"id": test_chat_id, "type": "private"},
                "from": {"first_name": "TestTrader"},
                "text": "/off",
            }
        }
        bot.handle_update(update_off)
        mock_rm.assert_called_with(test_chat_id)
        assert "PAUSED" in mock_send.call_args[0][1]

    with patch.object(AlertDispatcher, "add_extra_chat", return_value=True) as mock_add, \
         patch.object(bot, "_send_message", return_value=True) as mock_send, \
         patch.object(bot, "send_current_signal", return_value=True):

        update_on = {
            "update_id": 12348,
            "message": {
                "chat": {"id": test_chat_id, "type": "private"},
                "from": {"first_name": "TestTrader"},
                "text": "/on",
            }
        }
        bot.handle_update(update_on)
        mock_add.assert_called_with(test_chat_id)
        assert "ACTIVATED" in mock_send.call_args[0][1]


def test_alert_dispatcher_parallel_targets(tmp_path):
    with patch("services.alert_dispatcher.CONFIG_PATH", tmp_path / "missing_notifications_config.json"):
        disp = AlertDispatcher(bot_token="test-token-placeholder", chat_id="-100123456789")
        disp.extra_chats = ["111222333", "444555666"]
        payload = SniperAlertPayload(
            period_id="20261117100099999",
            direction="SMALL",
            consensus_ratio="24 / 24",
            conformal_guarantee="90% PAC",
            confidence="75.0%",
            entropy_score="0.20",
            recommended_stake="1u",
            size_prob="75.0%",
            predicted_color="Green",
            color_prob="60.0%",
            color_distribution="Green: 60% · Red: 40%",
            predicted_digit="3",
            digit_prob="25.0%",
            top3_digits="#3 (25%), #1 (20%), #7 (15%)",
            dual_leg_hedge="Color Hedge Active",
            is_sniper=True,
        )

        with patch.object(disp, "is_enabled", return_value=True), patch.object(disp, "dispatch_telegram", return_value=(True, "OK")) as mock_tg:
            sent = disp.dispatch(payload)
            assert sent is True
            # Should have called for channel and all extra chats
            all_targets = [disp.chat_id] + [x for x in disp.extra_chats if x != disp.chat_id]
            assert len(all_targets) == 3
            assert mock_tg.call_count == len(all_targets)
