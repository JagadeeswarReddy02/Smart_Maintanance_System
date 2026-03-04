
from PyQt6.QtWidgets import (QApplication, QWidget, QVBoxLayout, QPushButton, QLabel,
                             QTextEdit, QMessageBox, QTabWidget, QTableWidget,
                             QTableWidgetItem, QHBoxLayout, QHeaderView)
from PyQt6.QtGui import QFont
from data_handler import load_technicians, load_jobs, save_technicians, save_jobs, save_assignments
from optimizer import optimize_assignments
from models import Technician, Job

class AssignmentApp(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Smart Maintenance Assignment System")
        self.setGeometry(100, 100, 900, 650)
        self.technicians = load_technicians('data/technicians.csv')
        self.jobs = load_jobs('data/jobs.csv')
        self.assignments = []

        main_layout = QVBoxLayout()
        self.tabs = QTabWidget()
        self.tech_table = QTableWidget()
        self.job_table = QTableWidget()

        self.setup_table(self.tech_table, ['Name', 'Skills', 'Location', 'Experience'], self.technicians, True)
        self.setup_table(self.job_table, ['Job ID', 'Required Skill', 'Location'], self.jobs, False)

        self.tabs.addTab(self.tech_table, "Technicians")
        self.tabs.addTab(self.job_table, "Jobs")

        buttons = QHBoxLayout()
        add_t = QPushButton("Add Technician"); add_t.clicked.connect(lambda: self.add_row(self.tech_table))
        del_t = QPushButton("Delete Technician"); del_t.clicked.connect(lambda: self.delete_row(self.tech_table))
        add_j = QPushButton("Add Job"); add_j.clicked.connect(lambda: self.add_row(self.job_table))
        del_j = QPushButton("Delete Job"); del_j.clicked.connect(lambda: self.delete_row(self.job_table))
        buttons.addWidget(add_t); buttons.addWidget(del_t); buttons.addWidget(add_j); buttons.addWidget(del_j)

        self.output = QTextEdit(); self.output.setReadOnly(True); self.output.setFont(QFont("Consolas", 10))
        run_btn = QPushButton("Run Optimization"); run_btn.clicked.connect(self.run_optimization)
        export_btn = QPushButton("Export Assignments"); export_btn.clicked.connect(self.export_assignments)
        save_btn = QPushButton("Save All Changes"); save_btn.clicked.connect(self.save_all)

        main_layout.addWidget(self.tabs); main_layout.addLayout(buttons)
        main_layout.addWidget(QLabel("Assignment Results:")); main_layout.addWidget(self.output)
        main_layout.addWidget(run_btn); main_layout.addWidget(export_btn); main_layout.addWidget(save_btn)
        self.setLayout(main_layout)

    def setup_table(self, table, headers, data, is_tech=True):
        table.setColumnCount(len(headers))
        table.setHorizontalHeaderLabels(headers)
        table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        table.setRowCount(len(data))
        for row, item in enumerate(data):
            if is_tech:
                values = [item.name, '|'.join(item.skills), item.location, str(int(item.experience))]
            else:
                values = [item.job_id, item.required_skill, item.location]
            for col, val in enumerate(values):
                table.setItem(row, col, QTableWidgetItem(val))

    def add_row(self, table):
        r = table.rowCount()
        table.insertRow(r)
        for c in range(table.columnCount()):
            table.setItem(r, c, QTableWidgetItem(""))

    def delete_row(self, table):
        rows = list({idx.row() for idx in table.selectedIndexes()})
        for r in sorted(rows, reverse=True):
            table.removeRow(r)

    def save_all(self):
        self.technicians = []
        for r in range(self.tech_table.rowCount()):
            name = (self.tech_table.item(r, 0) or QTableWidgetItem("")).text()
            skills = (self.tech_table.item(r, 1) or QTableWidgetItem("")).text().split('|')
            loc = (self.tech_table.item(r, 2) or QTableWidgetItem("")).text()
            exp = (self.tech_table.item(r, 3) or QTableWidgetItem("0")).text()
            self.technicians.append(Technician(name, [s.strip() for s in skills if s.strip()], loc, int(exp or 0)))

        self.jobs = []
        for r in range(self.job_table.rowCount()):
            job_id = (self.job_table.item(r, 0) or QTableWidgetItem("")).text()
            req = (self.job_table.item(r, 1) or QTableWidgetItem("")).text()
            loc = (self.job_table.item(r, 2) or QTableWidgetItem("")).text()
            self.jobs.append(Job(job_id, req, loc))

        save_technicians('data/technicians.csv', self.technicians)
        save_jobs('data/jobs.csv', self.jobs)
        QMessageBox.information(self, "Saved", "Changes saved to CSV files.")

    def run_optimization(self):
        self.assignments = optimize_assignments(self.technicians, self.jobs)
        if self.assignments:
            lines = [f"{t} → Job {j} — {e} yrs — {d} km" for t, j, e, d in self.assignments]
            self.output.setText("\n".join(lines))
        else:
            self.output.setText("No assignments possible.")

    def export_assignments(self):
        if self.assignments:
            save_assignments('data/assignments.csv', self.assignments)
            QMessageBox.information(self, "Exported", "Assignments saved to assignments.csv")
        else:
            QMessageBox.warning(self, "Warning", "No assignments to export. Run optimization first.")
