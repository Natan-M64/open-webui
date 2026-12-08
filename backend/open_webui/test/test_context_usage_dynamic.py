import asyncio
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from open_webui.utils.context_compaction import get_chat_context_usage


class TestGetChatContextUsage(unittest.TestCase):
    def test_uses_model_context_length_when_model_id_not_passed(self):
        chat = SimpleNamespace(
            id='chat-1',
            current_message_id='m2',
            chat={
                'models': ['ocg/deepseek-v4.1-flash-free'],
                'params': {},
                'history': {
                    'currentId': 'm2',
                    'messages': {
                        'm1': {'id': 'm1', 'role': 'user', 'content': 'hi', 'parentId': None},
                        'm2': {
                            'id': 'm2',
                            'role': 'assistant',
                            'content': 'hello',
                            'model': 'ocg/deepseek-v4.1-flash-free',
                            'parentId': 'm1',
                        },
                    },
                },
            },
        )
        fake_models = {
            'ocg/deepseek-v4.1-flash-free': {'context_length': 200000},
        }
        fake_config = {
            'enable': True,
            'token_threshold': 800000,
            'token_cap': 800000,
            'explicit_token_cap': 800000,
            'retention_percentage': 40,
            'prompt_template': '',
        }

        with (
            patch('open_webui.utils.context_compaction._load_config', new=AsyncMock(return_value=fake_config)),
            patch(
                'open_webui.utils.context_compaction.Chats.get_messages_map_by_chat_id',
                new=AsyncMock(return_value=chat.chat['history']['messages']),
            ),
        ):
            usage = asyncio.run(get_chat_context_usage(chat, models=fake_models))

        self.assertIsNotNone(usage)
        self.assertEqual(usage['threshold'], 160000)

    def test_respects_lower_explicit_cap(self):
        chat = SimpleNamespace(
            id='chat-2',
            current_message_id='m1',
            chat={
                'models': ['big-1m-model'],
                'params': {},
                'history': {
                    'currentId': 'm1',
                    'messages': {
                        'm1': {'id': 'm1', 'role': 'user', 'content': 'hi', 'parentId': None},
                    },
                },
            },
        )
        fake_models = {'big-1m-model': {'context_length': 1000000}}
        fake_config = {
            'enable': True,
            'token_threshold': 190000,
            'token_cap': 190000,
            'explicit_token_cap': 190000,
            'retention_percentage': 40,
            'prompt_template': '',
        }

        with (
            patch('open_webui.utils.context_compaction._load_config', new=AsyncMock(return_value=fake_config)),
            patch(
                'open_webui.utils.context_compaction.Chats.get_messages_map_by_chat_id',
                new=AsyncMock(return_value=chat.chat['history']['messages']),
            ),
        ):
            usage = asyncio.run(get_chat_context_usage(chat, models=fake_models))

        self.assertEqual(usage['threshold'], 190000)


if __name__ == '__main__':
    unittest.main()
