# -*- coding: utf-8 -*-
import sys
import os
import time
import json
import uuid
import threading
from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QTextEdit, QLineEdit, QPushButton, QTabWidget, QLabel, QScrollArea,
    QFileDialog, QSplitter, QListWidget, QListWidgetItem, QMenu, QMessageBox, QAbstractItemView, QMessageBox
)
from PyQt6.QtGui import QFont
from PyQt6.QtCore import Qt, QObject, pyqtSignal, QTimer

# --- AI/ML ライブラリ ---
import fitz  # PyMuPDF


# --- RAG (LangChain) ライブラリ ---
from langchain_community.llms import Ollama
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate

# --- 定数 ---
WINDOW_WIDTH = 1280
WINDOW_HEIGHT = 768
OUTPUT_DIR = "outputs"
CONVERSATION_DIR = "conversations"
FONT_PATH = "/System/Library/Fonts/Hiragino Sans GB.ttc"
FONT_SIZE = 16
OLLAMA_MODEL_ID = "hf.co/elyza/Llama-3-ELYZA-JP-8B-GGUF:Q4_K_M"

# --- スタイルシート (QSS) ---
qss_lines = [
    'QWidget { font-family: "sans-serif"; background-color: #f9f9f9; color: #333; }',
    'QMainWindow { background-color: #fff; }',
    'QTabWidget::pane { border: none; }',
    'QTabBar::tab { background: #f0f0f0; color: #555; padding: 12px 20px; border-top-left-radius: 8px; border-top-right-radius: 8px; font-size: 14px; margin-right: 2px; }',
    'QTabBar::tab:selected { background: #e8eaf6; color: #3f51b5; font-weight: bold; }',
    'QTabBar::tab:hover { background: #e8e8e8; }',
    'QScrollArea { border: none; }',
    '#chat_history_widget { background-color: #fff; }',
    '.chat-bubble-container { margin-bottom: 10px; }',
    '.chat-bubble { background-color: #f0f4f8; border-radius: 15px; padding: 12px; max-width: 75%; }',
    '.chat-bubble[sender="user"] { background-color: #e8eaf6; }',
    '.chat-bubble-label { font-size: 15px; color: #212121; }',
    'QLineEdit, QTextEdit { background-color: #fff; border: 1px solid #ddd; border-radius: 8px; padding: 10px; font-size: 15px; }',
    'QLineEdit:focus, QTextEdit:focus { border: 1px solid #8c9eff; }',
    'QPushButton { background-color: #3f51b5; color: white; border: none; border-radius: 8px; padding: 12px 20px; font-size: 15px; font-weight: bold; }',
    'QPushButton:hover { background-color: #5c6bc0; }',
    'QPushButton:pressed { background-color: #303f9f; }',
    'QPushButton:disabled { background-color: #aaa; color: #eee; }',
    'QLabel { font-size: 14px; }',
    'QListWidget { border: 1px solid #ddd; border-radius: 8px; }',
    'QListWidget::item { padding: 10px; }',
    'QListWidget::item:selected { background-color: #e8eaf6; color: #3f51b5; }',
    'QSplitter::handle { background-color: #ddd; }',
    'QSplitter::handle:horizontal { width: 1px; }',
    'QScrollBar:vertical { border: none; background: #f9f9f9; width: 10px; margin: 0; }',
    'QScrollBar::handle:vertical { background: #ccc; min-height: 25px; border-radius: 5px; }',
    'QScrollBar::handle:vertical:hover { background: #bbb; }',
    'QScrollBar:horizontal { border: none; background: #f9f9f9; height: 10px; margin: 0; }',
    'QScrollBar::handle:horizontal { background: #ccc; min-width: 25px; border-radius: 5px; }',
    'QScrollBar::handle:horizontal:hover { background: #bbb; }',
    'QScrollBar::add-line, QScrollBar::sub-line { border: none; background: none; }',
    'QScrollBar::add-page, QScrollBar::sub-page { background: none; }'
]
STYLESHEET = '\n'.join(qss_lines)

# --- UI更新用シグナル ---
class WorkerSignals(QObject):
    caption_model_loading = pyqtSignal()
    caption_model_loaded = pyqtSignal()
    agent_response_received = pyqtSignal(str)
    error = pyqtSignal(str)
    rag_status_updated = pyqtSignal(str)
    rag_ready = pyqtSignal()
    log_message = pyqtSignal(str, str)
    file_status_updated = pyqtSignal(str)
    knowledge_source_added = pyqtSignal(str)

# --- RAG & Ollama管理クラス ---
class AgentManager:
    def __init__(self, signals):
        self.signals = signals
        self.rag_chain = None
        self.llm = Ollama(model=OLLAMA_MODEL_ID)
        self.llm_lock = threading.Lock()
        self.vectorstore = None
        self.retriever = None
        self.knowledge_sources = {}
        # 共通で使うコンポーネントを初期化
        self.embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
        self.text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)

    def setup_rag_chain(self, folder_path):
        threading.Thread(target=self._setup_rag_task, args=(folder_path,), daemon=True).start()

    def _setup_rag_task(self, folder_path):
        try:
            self.signals.rag_status_updated.emit(f"'{os.path.basename(folder_path)}' を読み込み中...")
            loader = DirectoryLoader(folder_path, glob="**/*.txt", loader_cls=TextLoader, show_progress=True)
            docs = loader.load()
            if not docs:
                self.signals.error.emit("指定されたフォルダに .txt ファイルが見つかりません。")
                return

            self.signals.rag_status_updated.emit("テキストを分割中...")
            splits = self.text_splitter.split_documents(docs)
            source_name = f"フォルダ: {os.path.basename(folder_path)}"
            self.knowledge_sources[source_name] = splits
            self.signals.knowledge_source_added.emit(source_name)
            self.activate_knowledge([source_name])

        except Exception as e:
            self.signals.error.emit(f"RAGセットアップエラー: {e}")

    def add_knowledge_source(self, document_content, source_name):
        threading.Thread(target=self._add_knowledge_source_task, args=(document_content, source_name), daemon=True).start()

    def _add_knowledge_source_task(self, document_content, source_name):
        try:
            from langchain_core.documents import Document
            self.signals.rag_status_updated.emit(f"'{source_name}' を知識ソースとして追加中...")
            
            doc = Document(page_content=document_content, metadata={"source": source_name})
            splits = self.text_splitter.split_documents([doc])
            self.knowledge_sources[source_name] = splits
            self.signals.knowledge_source_added.emit(source_name)
            # ファイル追加時は自動でアクティブにする
            self.activate_knowledge([source_name])

        except Exception as e:
            self.signals.error.emit(f"知識ソースの追加エラー: {e}")

    def activate_knowledge(self, source_names):
        threading.Thread(target=self._activate_knowledge_task, args=(source_names,), daemon=True).start()

    def _activate_knowledge_task(self, source_names):
        try:
            display_name = ", ".join(source_names)
            self.signals.rag_status_updated.emit(f"'{display_name}' の知識を有効化中...")
            
            all_splits = []
            for name in source_names:
                splits = self.knowledge_sources.get(name)
                if splits:
                    all_splits.extend(splits)

            if not all_splits:
                raise Exception("選択された知識ソースから有効なドキュメントが見つかりません。")

            self.vectorstore = FAISS.from_documents(documents=all_splits, embedding=self.embeddings)
            self._update_rag_chain()
            
            self.signals.rag_ready.emit()
            self.signals.rag_status_updated.emit(f"準備完了: '{display_name}' の内容について質問できます。")
        except Exception as e:
            self.signals.error.emit(f"知識の有効化エラー: {e}")

    def _update_rag_chain(self):
        """VectorstoreからRetrieverとRAG Chainを更新する"""
        from langchain_core.prompts import PromptTemplate

        self.retriever = self.vectorstore.as_retriever()

        # 各ドキュメントがLLMに渡される際のフォーマットを定義
        document_prompt = PromptTemplate.from_template("""--- 「{source}」からの引用 ---
{page_content}""")

        # LLMへのシステム全体の指示を定義
        system_prompt_template = """あなたは複数の文書を参照して回答する優秀なアシスタントです。
以下のコンテキスト（引用）を参考に、質問に答えてください。
複数の文書からの情報を統合し、どの情報がどの文書から来たかを示しながら、分かりやすく回答してください。

--- コンテキスト ---
{context}
--- """

        prompt = ChatPromptTemplate.from_messages([
            ("system", system_prompt_template),
            ("human", "{input}"),
        ])
        
        with self.llm_lock:
            question_answer_chain = create_stuff_documents_chain(
                llm=self.llm,
                prompt=prompt,
                document_prompt=document_prompt,
                document_separator="\n\n"
            )
            self.rag_chain = create_retrieval_chain(self.retriever, question_answer_chain)

    def get_response(self, user_input, conversation_history):
        if self.rag_chain:
            threading.Thread(target=self._invoke_rag_chain, args=(user_input,), daemon=True).start()
        else:
            prompt_jp = f"""あなたは親切なAIアシスタントです。以下の質問に日本語で回答してください。

質問: {user_input}"""
            threading.Thread(target=self._invoke_llm, args=(prompt_jp,), daemon=True).start()

    def invoke_llm_safe(self, prompt):
        with self.llm_lock:
            return self.llm.invoke(prompt)

    def _invoke_rag_chain(self, user_input):
        try:
            with self.llm_lock:
                response = self.rag_chain.invoke({"input": user_input})
            self.signals.agent_response_received.emit(response["answer"])
        except Exception as e:
            self.signals.error.emit(f"RAG応答生成エラー: {e}")

    def _invoke_llm(self, user_input):
        try:
            response = self.invoke_llm_safe(user_input)
            self.signals.agent_response_received.emit(response)
        except Exception as e:
            self.signals.error.emit(f"LLM応答生成エラー: {e}")


# --- メインウィンドウクラス ---
class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Local Native AI Agent"); self.setGeometry(100, 100, WINDOW_WIDTH, WINDOW_HEIGHT)
        
        self.signals = WorkerSignals()
        self.agent_manager = AgentManager(self.signals)

        self.loading_timer = QTimer(self)
        self.loading_label = None
        self.loading_base_text = ""
        self.loading_dot_count = 0

        self.conversation_list_widget = None
        self.chat_layout = None
        self.current_conversation_id = None
        self.conversations = {}
        self.conversation_dir = CONVERSATION_DIR

        self.tabs = QTabWidget(); self.setCentralWidget(self.tabs)
        self.create_agent_tab()
        self.create_code_tab()
        
        # self.conversation_list_widget.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu) # Moved

        self.setup_connections()
        self.load_conversations()

    def setup_connections(self):
        self.loading_timer.timeout.connect(self.animate_loading_text)
        self.signals.agent_response_received.connect(self.on_agent_response_received)
        self.signals.error.connect(self.on_agent_error)
        self.signals.rag_status_updated.connect(self.on_rag_status_updated)
        self.signals.rag_ready.connect(self.on_rag_ready)
        self.signals.log_message.connect(self.add_message_to_chat)
        self.signals.file_status_updated.connect(self.on_file_status_updated)
        self.signals.knowledge_source_added.connect(self.on_knowledge_source_added)
        if self.conversation_list_widget:
            self.conversation_list_widget.currentItemChanged.connect(self.on_conversation_selected)
            # self.conversation_list_widget.customContextMenuRequested.connect(self.show_conversation_context_menu) # Moved
        if self.knowledge_list_widget:
            self.activate_knowledge_button.clicked.connect(self.on_activate_button_clicked)

    def show_conversation_context_menu(self, position):
        item = self.conversation_list_widget.itemAt(position)
        if not item:
            return

        menu = QMenu()
        delete_action = menu.addAction("この会話を削除")
        action = menu.exec(self.conversation_list_widget.mapToGlobal(position))

        if action == delete_action:
            self.delete_selected_conversation()

    def delete_selected_conversation(self):
        current_item = self.conversation_list_widget.currentItem()
        if not current_item:
            return

        conv_id = current_item.data(Qt.ItemDataRole.UserRole)
        conv_title = self.conversations.get(conv_id, {}).get('title', 'この会話')

        reply = QMessageBox.question(self, '削除の確認', 
                                     f"本当に「{conv_title}」を削除しますか？\nこの操作は元に戻せません。",
                                     QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                                     QMessageBox.StandardButton.No)

        if reply == QMessageBox.StandardButton.Yes:
            if conv_id in self.conversations:
                del self.conversations[conv_id]

            self.conversation_list_widget.takeItem(self.conversation_list_widget.row(current_item))

            threading.Thread(target=self.delete_conversation_data, args=(conv_id,), daemon=True).start()

            if conv_id == self.current_conversation_id:
                self.start_new_conversation()

    def delete_conversation_data(self, conv_id):
        try:
            filepath = os.path.join(self.conversation_dir, f"{conv_id}.json")
            if os.path.exists(filepath):
                os.remove(filepath)
                print(f"Deleted conversation file: {filepath}")
        except Exception as e:
            print(f"Error deleting conversation file: {e}")

    def create_agent_tab(self):
        tab = QWidget()
        main_layout = QHBoxLayout(tab)
        
        splitter = QSplitter(Qt.Orientation.Horizontal)

        # Left panel for conversation history
        left_panel = QWidget()
        left_layout = QVBoxLayout(left_panel)
        left_layout.setContentsMargins(10, 10, 10, 10)
        
        new_chat_button = QPushButton("新しいチャット (+)")
        new_chat_button.clicked.connect(self.start_new_conversation)
        
        self.conversation_list_widget = QListWidget()
        self.conversation_list_widget.setObjectName("conversationList")
        self.conversation_list_widget.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.conversation_list_widget.customContextMenuRequested.connect(self.show_conversation_context_menu)

        left_layout.addWidget(new_chat_button)
        left_layout.addWidget(QLabel("会話履歴"))
        left_layout.addWidget(self.conversation_list_widget)

        # Right panel for chat interface
        right_panel = QWidget()
        right_layout = QVBoxLayout(right_panel)
        right_layout.setContentsMargins(10, 10, 10, 10)
        right_layout.setSpacing(15)

        # --- Top controls (Knowledge Sources, RAG, File upload) ---
        top_controls_layout = QHBoxLayout()

        # Left side for controls
        controls_v_layout = QVBoxLayout()
        
        rag_buttons_layout = QHBoxLayout()
        self.select_folder_button = QPushButton("フォルダから追加")
        self.select_folder_button.clicked.connect(self.select_folder)
        self.upload_file_button = QPushButton("ファイルから追加")
        self.upload_file_button.clicked.connect(self.upload_file)
        rag_buttons_layout.addWidget(self.select_folder_button)
        rag_buttons_layout.addWidget(self.upload_file_button)
        controls_v_layout.addLayout(rag_buttons_layout)

        status_layout = QVBoxLayout()
        self.rag_status_label = QLabel("知識ソースを選択または追加してください。")
        self.rag_status_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.file_status_label = QLabel("")
        self.file_status_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        status_layout.addWidget(self.rag_status_label)
        status_layout.addWidget(self.file_status_label)
        controls_v_layout.addLayout(status_layout)
        
        left_widget = QWidget()
        left_widget.setLayout(controls_v_layout)

        # Right side for knowledge list
        knowledge_area_layout = QVBoxLayout()
        knowledge_area_layout.addWidget(QLabel("利用可能な知識ソース"))
        self.knowledge_list_widget = QListWidget()
        self.knowledge_list_widget.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.knowledge_list_widget.setToolTip("Ctrl(Cmd)やShiftキーで複数選択できます。")
        knowledge_area_layout.addWidget(self.knowledge_list_widget)
        self.activate_knowledge_button = QPushButton("選択した知識でAIを準備")
        self.activate_knowledge_button.setToolTip("リストで選択した知識ソースをAIに読み込ませます。")
        knowledge_area_layout.addWidget(self.activate_knowledge_button)
        
        right_widget = QWidget()
        right_widget.setLayout(knowledge_area_layout)

        top_controls_layout.addWidget(left_widget, 1)
        top_controls_layout.addWidget(right_widget, 2)

        right_layout.addLayout(top_controls_layout)
        
        # --- Chat area ---
        self.agent_tab_scroll_area = QScrollArea(); self.agent_tab_scroll_area.setWidgetResizable(True)
        chat_widget = QWidget(); chat_widget.setObjectName("chat_history_widget")
        self.chat_layout = QVBoxLayout(chat_widget); self.chat_layout.addStretch()
        self.agent_tab_scroll_area.setWidget(chat_widget)
        right_layout.addWidget(self.agent_tab_scroll_area)

        # --- Input area ---
        input_layout = QHBoxLayout()
        self.agent_input = QLineEdit(); self.agent_input.setPlaceholderText("メッセージを送信...")
        self.agent_input.returnPressed.connect(self.send_agent_message)
        self.send_button = QPushButton("送信"); self.send_button.clicked.connect(self.send_agent_message)
        input_layout.addWidget(self.agent_input); input_layout.addWidget(self.send_button)
        right_layout.addLayout(input_layout)

        splitter.addWidget(left_panel)
        splitter.addWidget(right_panel)
        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 3)
        
        main_layout.addWidget(splitter)
        self.tabs.addTab(tab, "AIエージェント")

    def load_conversations(self):
        if not os.path.exists(self.conversation_dir):
            os.makedirs(self.conversation_dir)
        
        self.conversations = {}
        for filename in os.listdir(self.conversation_dir):
            if filename.endswith(".json"):
                filepath = os.path.join(self.conversation_dir, filename)
                try:
                    with open(filepath, 'r', encoding='utf-8') as f:
                        data = json.load(f)
                        conv_id = data['id']
                        self.conversations[conv_id] = data
                except (json.JSONDecodeError, KeyError) as e:
                    print(f"Error loading conversation {filename}: {e}")
        
        self.update_conversation_list()
        self.start_new_conversation()

    def update_conversation_list(self):
        try:
            self.conversation_list_widget.currentItemChanged.disconnect(self.on_conversation_selected)
        except TypeError:
            pass # Was not connected yet
        self.conversation_list_widget.clear() 
        
        sorted_convs = sorted(self.conversations.values(), key=lambda x: x.get('timestamp', 0), reverse=True)
        
        for conv in sorted_convs:
            item = QListWidgetItem(conv['title'])
            item.setData(Qt.ItemDataRole.UserRole, conv['id'])
            self.conversation_list_widget.addItem(item)
        
        self.conversation_list_widget.currentItemChanged.connect(self.on_conversation_selected)

    def start_new_conversation(self):
        self.current_conversation_id = None
        self.clear_chat_display()
        self.add_message_to_chat("こんにちは！ローカルAIエージェントです。フォルダを選択すると、その内容に関する質問に答えられます。画像やExcelファイルもアップロードして解析できます。", "agent", is_new_conversation=True)
        self.agent_input.setFocus()
        self.conversation_list_widget.setCurrentItem(None)

    def on_conversation_selected(self, current_item, previous_item):
        if current_item is None:
            return
        
        conv_id = current_item.data(Qt.ItemDataRole.UserRole)
        if conv_id == self.current_conversation_id:
            return

        self.current_conversation_id = conv_id
        self.clear_chat_display()
        
        conversation = self.conversations.get(conv_id, {})
        history = conversation.get("history", [])
        
        for message in history:
            self.add_message_to_chat(message["content"], message["sender"], is_new_conversation=True)

    def save_conversation(self):
        if not self.current_conversation_id:
            return
        
        conv_data = self.conversations.get(self.current_conversation_id)
        if not conv_data:
            return
            
        filepath = os.path.join(self.conversation_dir, f"{self.current_conversation_id}.json")
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(conv_data, f, ensure_ascii=False, indent=4)

    def clear_chat_display(self):
        while self.chat_layout.count() > 1: # Keep the stretch
            child = self.chat_layout.takeAt(0)
            if child.widget():
                child.widget().deleteLater()

    def send_agent_message(self):
        user_input = self.agent_input.text().strip()
        if not user_input: return

        is_new = self.current_conversation_id is None
        if is_new:
            self.current_conversation_id = str(uuid.uuid4())
            title = user_input[:30] + "..." if len(user_input) > 30 else user_input
            self.conversations[self.current_conversation_id] = {
                "id": self.current_conversation_id,
                "title": title,
                "timestamp": time.time(),
                "history": []
            }
            self.clear_chat_display()

        self.add_message_to_chat(user_input, "user")
        
        if is_new:
            self.update_conversation_list()
            for i in range(self.conversation_list_widget.count()):
                item = self.conversation_list_widget.item(i)
                if item.data(Qt.ItemDataRole.UserRole) == self.current_conversation_id:
                    self.conversation_list_widget.setCurrentItem(item)
                    break
        
        self.set_agent_controls_enabled(False)
        history = self.conversations[self.current_conversation_id]['history']
        self.agent_manager.get_response(user_input, history)

    def on_agent_response_received(self, response):
        self.add_message_to_chat(response, "agent")
        self.set_agent_controls_enabled(True)
        self.agent_input.clear()

    def add_message_to_chat(self, text, sender, is_new_conversation=False):
        if not is_new_conversation and self.current_conversation_id:
            conv = self.conversations.get(self.current_conversation_id)
            if conv:
                 conv["history"].append({"sender": sender, "content": text})
                 threading.Thread(target=self.save_conversation, daemon=True).start()

        self.chat_layout.takeAt(self.chat_layout.count() - 1)
        self.chat_layout.addWidget(ChatBubble(text, sender))
        self.chat_layout.addStretch()
        # Scroll to bottom after the event loop has processed the new widget
        QTimer.singleShot(0, lambda: self.agent_tab_scroll_area.verticalScrollBar().setValue(self.agent_tab_scroll_area.verticalScrollBar().maximum()))

    def on_agent_error(self, message):
        print(f"エラー発生: {message}")
        self.stop_loading_animation()
        self.set_agent_controls_enabled(True)
        self.rag_status_label.setText("エラーが発生しました。")
        self.add_message_to_chat(f"エラー: {message}", "agent")

    def start_loading_animation(self, label, base_text):
        self.stop_loading_animation()
        self.loading_label = label
        self.loading_base_text = base_text
        self.loading_dot_count = 0
        self.loading_timer.start(500)

    def stop_loading_animation(self, final_text=""):
        self.loading_timer.stop()
        if self.loading_label:
            if final_text:
                self.loading_label.setText(final_text)
            self.loading_label = None

    def animate_loading_text(self):
        if self.loading_label:
            self.loading_dot_count = (self.loading_dot_count + 1) % 4
            dots = "." * self.loading_dot_count
            self.loading_label.setText(f"{self.loading_base_text}{dots}")

    def create_code_tab(self):
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setContentsMargins(20, 20, 20, 20); layout.setSpacing(15)
        prompt_label = QLabel("コード生成プロンプト（例: 'Pythonで九九表を作るコード'）")
        self.code_prompt = QLineEdit(); self.code_prompt.setPlaceholderText("生成したいコードの内容を入力...")
        self.code_generate_button = QPushButton("コード生成")
        self.code_generate_button.clicked.connect(self.generate_code)
        prompt_layout = QHBoxLayout()
        prompt_layout.addWidget(self.code_prompt)
        prompt_layout.addWidget(self.code_generate_button)
        layout.addWidget(prompt_label)
        layout.addLayout(prompt_layout)
        self.code_result = QTextEdit(); self.code_result.setReadOnly(True)
        layout.addWidget(QLabel("生成されたコード"))
        layout.addWidget(self.code_result)
        self.code_run_button = QPushButton("コードを実行")
        self.code_run_button.setEnabled(False)
        self.code_run_button.clicked.connect(self.run_generated_code)
        layout.addWidget(self.code_run_button)
        self.code_output = QTextEdit(); self.code_output.setReadOnly(True)
        layout.addWidget(QLabel("実行結果"))
        layout.addWidget(self.code_output)
        self.tabs.addTab(tab, "コード生成・実行")

    def generate_code(self):
        prompt = self.code_prompt.text().strip()
        if not prompt:
            self.code_result.setPlainText("プロンプトを入力してください。")
            return
        self.code_generate_button.setEnabled(False)
        self.code_result.setPlainText("AIがコードを生成中...")
        threading.Thread(target=self._generate_code_task, args=(prompt,), daemon=True).start()

    def _generate_code_task(self, prompt):
        try:
            code_prompt = (
                "あなたは親切なAIアシスタントです。以下のリクエストに対してPythonコードを生成してください。 "
                "コードのみを出力し、説明は不要です。 "
                "危険な操作（os.system、subprocess、ファイル削除、ネットワークアクセスなど）は使用しないでください。 "
                "標準ライブラリのみを使用してください。 "
                "リクエスト: " + prompt
            )
            raw_response = self.agent_manager.invoke_llm_safe(code_prompt)
            import re
            regex_pattern = r"```(?:python)?\n([\s\S]+?)```"
            code_blocks = re.findall(regex_pattern, raw_response)
            code = code_blocks[0].strip() if code_blocks else raw_response.strip()
            self.code_result.setPlainText(code)
            self.code_run_button.setEnabled(True)
        except Exception as e:
            self.code_result.setPlainText(f"コード生成エラー: {e}")
        finally:
            self.code_generate_button.setEnabled(True)

    def run_generated_code(self):
        code = self.code_result.toPlainText()
        if not code.strip():
            self.code_output.setPlainText("実行するコードがありません。")
            return
        
        forbidden = ["os.system", "subprocess", "eval", "exec", "open('/", "shutil.rmtree", "requests", "socket", "ftp", "http", "delete", "remove", "kill", "fork", "thread", "multiprocessing", "importlib"]
        if any(word in code for word in forbidden):
            self.code_output.setPlainText(f"警告: 危険な可能性のある操作が含まれているため実行できません。")
            return
        
        confirm = QMessageBox.question(self, "コード実行の確認", "以下のコードを実行しますか？\n\n" + code,
                                     QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                                     QMessageBox.StandardButton.No)
        if confirm == QMessageBox.StandardButton.No:
            self.code_output.setPlainText("コードの実行はキャンセルされました。")
            return
            
        self.code_run_button.setEnabled(False)
        self.code_output.setPlainText("コードを実行中...")
        threading.Thread(target=self._run_code_task, args=(code,), daemon=True).start()

    def _run_code_task(self, code):
        import tempfile
        import subprocess
        try:
            with tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False, encoding="utf-8") as tmp:
                tmp.write(code)
                tmp_path = tmp.name
            result = subprocess.run([sys.executable, tmp_path], capture_output=True, text=True, timeout=20, encoding="utf-8")
            output = result.stdout + "\n" + result.stderr
            self.code_output.setPlainText(output.strip())
        except Exception as e:
            self.code_output.setPlainText(f"コード実行エラー: {e}")
        finally:
            os.remove(tmp_path)
            self.code_run_button.setEnabled(True)

    def upload_file(self):
        file_path, _ = QFileDialog.getOpenFileName(self, "解析するファイルを選択", "", "ドキュメント (*.pdf *.xlsx *.xls)")
        if not file_path:
            self.signals.file_status_updated.emit("ファイルが選択されませんでした。")
            return
        ext = os.path.splitext(file_path)[1].lower()
        self.signals.file_status_updated.emit(f"解析中: {os.path.basename(file_path)}")
        self.add_message_to_chat(f"ファイルをアップロードしました: {os.path.basename(file_path)}", "user")
        threading.Thread(target=self.analyze_file_task, args=(file_path, ext), daemon=True).start()

    def analyze_file_task(self, file_path, ext):
        try:
            self.signals.log_message.emit("ファイル解析用のPythonコードを生成します...", "agent")

            # Step 1: Generate code to parse the file
            parsing_code = self._generate_parsing_code(file_path, ext)
            if not parsing_code:
                raise Exception("解析コードの生成に失敗しました。")

            self.signals.log_message.emit(f"生成された解析コードを実行します...", "agent")

            # Step 2: Run the generated code in a sandbox
            file_content, error = self._run_parser_code(parsing_code)
            if error:
                error_details = f"""解析コードの実行中にエラーが発生しました。<br>
<b>エラー詳細:</b><br>
<pre>{error}</pre>"""
                self.signals.error.emit(error_details)
                self.signals.file_status_updated.emit("解析エラー")
                return
            
            if not file_content.strip():
                raise Exception("ファイルから内容を抽出できませんでした。空のファイルか、非対応の形式の可能性があります。")

            # Step 3: Add the extracted content to the RAG knowledge base
            source_name = os.path.basename(file_path)
            self.agent_manager.add_knowledge_source(file_content, source_name)
            
            # The confirmation message is now sent from within the AgentManager after the process is complete.
            self.signals.file_status_updated.emit(f"知識追加完了: {source_name}")

        except Exception as e:
            error_message = f"ファイル解析プロセスでエラーが発生しました: {e}"
            self.signals.error.emit(error_message)
            self.signals.file_status_updated.emit("解析エラー")

    def _generate_parsing_code(self, file_path, ext):
        # PDFとExcelは安定した固定コードを使用
        if ext == ".pdf":
            example_code = f"import fitz; doc = fitz.open(r'{file_path}'); text = ''.join(page.get_text() for page in doc); print(text)"
            return example_code
        elif ext in [".xlsx", ".xls"]:
            example_code = f"import pandas as pd; df = pd.read_excel(r'{file_path}'); print(df.to_string())"
            return example_code

        # 上記以外のファイル形式の場合、AIによる動的生成を試みる
        self.signals.log_message.emit(f"対応が保証されていないファイル形式（{ext}）です。AIによる解析コードの自動生成を試みます...", "agent")
        
        # AIへのヒントと、失敗した場合のフォールバックコード
        fallback_code = f"with open(r'{file_path}', 'r', encoding='utf-8', errors='ignore') as f: print(f.read())"
        library = "適切なPythonライブラリ"

        prompt = f"""あなたはPythonのエキスパートです。
ファイル「{os.path.basename(file_path)}」の内容をテキストとして標準出力に書き出す、単一のPythonスクリプトを生成してください。
- ライブラリは{library}を使用してください。
- スクリプトは指定されたファイルを読み込み、その内容を `print()` する以外の処理を含めてはいけません。
- 説明やコメント、```python```のようなマークダウンは一切不要です。コードのみを出力してください。
- 絶対パス r'{file_path}' をそのまま使用してください。

--- コード例 ---
# テキストファイル (*.txt, *.md, *.csvなど) の場合:
# with open(r'{file_path}', 'r', encoding='utf-8', errors='ignore') as f: print(f.read())

# PowerPointファイル (*.pptx) の場合:
# from pptx import Presentation
# prs = Presentation(r'{file_path}')
# text = []
# for slide in prs.slides:
#     for shape in slide.shapes:
#         if hasattr(shape, "text"):
#             text.append(shape.text)
# print('\n'.join(text)) 
"""
        try:
            raw_response = self.agent_manager.invoke_llm_safe(prompt)
            # AIがコードを生成できなかった場合の簡易的なチェック
            if "import " not in raw_response and "open(" not in raw_response:
                self.signals.log_message.emit(f"AIによるコード生成に失敗したため、汎用的なテキスト読み込みを試みます。", "agent")
                return fallback_code
            return raw_response.strip()
        except Exception as e:
            self.signals.error.emit(f"解析コードのLLM生成エラー: {e}")
            return fallback_code # エラー時もフォールバックを試す

    def _run_parser_code(self, code):
        import tempfile
        import subprocess
        
        output, error = "", ""
        try:
            with tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False, encoding="utf-8") as tmp:
                tmp.write(code)
                tmp_path = tmp.name
            
            result = subprocess.run(
                [sys.executable, tmp_path], 
                capture_output=True, text=True, timeout=30, encoding="utf-8", errors='ignore'
            )
            output = result.stdout
            raw_stderr = result.stderr

            # Filter out known warnings from stderr
            # This is a heuristic and might need to be expanded
            if raw_stderr and "UserWarning: Data Validation extension is not supported" in raw_stderr:
                error = "" # Ignore this specific warning
            elif raw_stderr:
                error = raw_stderr # Keep other stderr content as actual error

        except Exception as e:
            error = str(e)
        finally:
            if 'tmp_path' in locals() and os.path.exists(tmp_path):
                os.remove(tmp_path)
        
        return output, error

    def select_folder(self):
        folder_path = QFileDialog.getExistingDirectory(self, "知識として読み込むフォルダを選択")
        if folder_path:
            self.set_agent_controls_enabled(False)
            self.agent_manager.setup_rag_chain(folder_path)

    def set_agent_controls_enabled(self, enabled):
        self.select_folder_button.setEnabled(enabled)
        self.agent_input.setEnabled(enabled)
        self.send_button.setEnabled(enabled)

    def on_rag_status_updated(self, status):
        self.rag_status_label.setText(status)

    def on_file_status_updated(self, status):
        self.file_status_label.setText(status)

    def on_rag_ready(self):
        self.set_agent_controls_enabled(True)

    # --- 画像解析関連のメソッドはすべて削除されました ---

    def on_knowledge_source_added(self, source_name):
        """新しい知識ソースが追加されたときにリストを更新する"""
        # 同じ名前のソースが既にあれば更新、なければ追加
        items = self.knowledge_list_widget.findItems(source_name, Qt.MatchFlag.MatchExactly)
        if not items:
            self.knowledge_list_widget.addItem(source_name)
        # 新しく追加/更新された項目を選択状態にする
        # findItemsはリストを返すので、最初の要素を取得
        item = self.knowledge_list_widget.findItems(source_name, Qt.MatchFlag.MatchExactly)[0]
        self.knowledge_list_widget.setCurrentItem(item)

    def on_activate_button_clicked(self):
        """「選択した知識でAIを準備」ボタンが押されたときの処理"""
        selected_items = self.knowledge_list_widget.selectedItems()
        if not selected_items:
            QMessageBox.warning(self, "知識未選択", "リストから少なくとも1つの知識ソースを選択してください。")
            return
            
        source_names = [item.text() for item in selected_items]
        
        self.set_agent_controls_enabled(False)
        self.rag_status_label.setText(f"{len(source_names)}個の知識を読み込み中...")
        self.agent_manager.activate_knowledge(source_names)


class ChatBubble(QWidget):
    def __init__(self, text, sender):
        super().__init__()
        self.setObjectName("chat-bubble-container")

        bubble = QWidget()
        bubble.setObjectName("chat-bubble")
        bubble.setProperty("sender", sender)

        label = QLabel(text)
        label.setObjectName("chat-bubble-label")
        label.setWordWrap(True)
        label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse | Qt.TextInteractionFlag.TextSelectableByKeyboard)

        bubble_layout = QVBoxLayout(bubble)
        bubble_layout.addWidget(label)

        main_layout = QHBoxLayout(self)
        main_layout.setContentsMargins(0, 0, 0, 0)
        if sender == "user":
            main_layout.addStretch()
            main_layout.addWidget(bubble)
        else:
            main_layout.addWidget(bubble)
            main_layout.addStretch()

if __name__ == "__main__":
    app = QApplication(sys.argv)
    app.setStyleSheet(STYLESHEET)
    window = MainWindow()
    window.show()
    sys.exit(app.exec())