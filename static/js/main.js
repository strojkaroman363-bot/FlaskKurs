// Основной JavaScript файл для RUL Predictor

// Глобальные переменные и константы
const APP_CONFIG = {
    debug: true,
    apiBaseUrl: window.location.origin,
    maxFileSize: 16 * 1024 * 1024, // 16MB
    supportedFormats: ['.txt', '.csv']
};

// Утилиты
const Utils = {
    // Форматирование размера файла
    formatBytes: function(bytes, decimals = 2) {
        if (bytes === 0) return '0 Bytes';
        
        const k = 1024;
        const dm = decimals < 0 ? 0 : decimals;
        const sizes = ['Bytes', 'KB', 'MB', 'GB'];
        
        const i = Math.floor(Math.log(bytes) / Math.log(k));
        
        return parseFloat((bytes / Math.pow(k, i)).toFixed(dm)) + ' ' + sizes[i];
    },
    
    // Форматирование числа
    formatNumber: function(num, decimals = 2) {
        return parseFloat(num).toFixed(decimals);
    },
    
    // Проверка поддержки формата файла
    isValidFileType: function(filename) {
        const extension = filename.split('.').pop().toLowerCase();
        return APP_CONFIG.supportedFormats.includes('.' + extension);
    },
    
    // Проверка размера файла
    isValidFileSize: function(size) {
        return size <= APP_CONFIG.maxFileSize;
    },
    
    // Создание уникального ID
    generateId: function(prefix = 'id') {
        return prefix + '-' + Math.random().toString(36).substr(2, 9);
    },
    
    // Копирование текста в буфер обмена
    copyToClipboard: async function(text) {
        try {
            await navigator.clipboard.writeText(text);
            return true;
        } catch (err) {
            console.error('Ошибка копирования в буфер обмена:', err);
            return false;
        }
    },
    
    // Показ уведомления
    showNotification: function(message, type = 'info', duration = 3000) {
        // Создаем элемент уведомления
        const notification = document.createElement('div');
        notification.className = `alert alert-${type} alert-dismissible fade show position-fixed`;
        notification.style.cssText = `
            top: 20px;
            right: 20px;
            z-index: 9999;
            min-width: 300px;
            box-shadow: 0 4px 6px rgba(0,0,0,0.1);
        `;
        
        notification.innerHTML = `
            ${message}
            <button type="button" class="btn-close" data-bs-dismiss="alert"></button>
        `;
        
        // Добавляем в документ
        document.body.appendChild(notification);
        
        // Удаляем через указанное время
        if (duration > 0) {
            setTimeout(() => {
                if (notification.parentNode) {
                    notification.parentNode.removeChild(notification);
                }
            }, duration);
        }
        
        return notification;
    }
};

// Модуль для работы с загрузкой файлов
const FileUploader = {
    // Инициализация загрузчика файлов
    init: function(dropAreaId, fileInputId, browseBtnId) {
        const dropArea = document.getElementById(dropAreaId);
        const fileInput = document.getElementById(fileInputId);
        const browseBtn = document.getElementById(browseBtnId);
        
        if (!dropArea || !fileInput || !browseBtn) {
            console.error('Не найдены необходимые элементы для загрузки файлов');
            return;
        }
        
        // Обработчик для кнопки "Выбрать файл"
        browseBtn.addEventListener('click', () => {
            fileInput.click();
        });
        
        // Обработчик изменения файла в input
        fileInput.addEventListener('change', (e) => {
            this.handleFiles(e.target.files);
        });
        
        // Обработчики для перетаскивания
        dropArea.addEventListener('dragover', (e) => {
            e.preventDefault();
            dropArea.classList.add('dragover');
        });
        
        dropArea.addEventListener('dragleave', () => {
            dropArea.classList.remove('dragover');
        });
        
        dropArea.addEventListener('drop', (e) => {
            e.preventDefault();
            dropArea.classList.remove('dragover');
            
            const files = e.dataTransfer.files;
            if (files.length) {
                fileInput.files = files;
                this.handleFiles(files);
            }
        });
        
        console.log('FileUploader инициализирован');
    },
    
    // Обработка выбранных файлов
    handleFiles: function(files) {
        const fileList = document.querySelector('.file-list');
        const fileListContainer = document.getElementById('file-list-container');
        
        if (!fileList || !fileListContainer) {
            console.error('Не найден контейнер для списка файлов');
            return;
        }
        
        // Очищаем список
        fileList.innerHTML = '';
        
        // Обрабатываем каждый файл
        Array.from(files).forEach(file => {
            // Проверяем размер файла
            if (!Utils.isValidFileSize(file.size)) {
                Utils.showNotification(
                    `Файл "${file.name}" превышает максимальный размер (16MB)`,
                    'danger'
                );
                return;
            }
            
            // Проверяем формат файла
            if (!Utils.isValidFileType(file.name)) {
                Utils.showNotification(
                    `Файл "${file.name}" имеет неподдерживаемый формат`,
                    'danger'
                );
                return;
            }
            
            // Добавляем файл в список
            const listItem = this.createFileListItem(file);
            fileList.appendChild(listItem);
        });
        
        // Показываем список, если есть файлы
        if (fileList.children.length > 0) {
            fileListContainer.classList.remove('d-none');
        }
    },
    
    // Создание элемента списка файлов
    createFileListItem: function(file) {
        const listItem = document.createElement('div');
        listItem.className = 'list-group-item list-group-item-action';
        listItem.id = Utils.generateId('file');
        
        listItem.innerHTML = `
            <div class="d-flex justify-content-between align-items-center">
                <div>
                    <i class="bi bi-file-earmark-text"></i>
                    <strong>${file.name}</strong>
                    <div class="text-muted small">
                        ${Utils.formatBytes(file.size)} • ${file.type || 'Неизвестный тип'}
                    </div>
                </div>
                <div>
                    <button type="button" class="btn btn-sm btn-outline-danger remove-file">
                        <i class="bi bi-x"></i>
                    </button>
                </div>
            </div>
        `;
        
        // Обработчик удаления файла
        listItem.querySelector('.remove-file').addEventListener('click', () => {
            listItem.remove();
            
            // Скрываем список, если файлов нет
            const fileList = document.querySelector('.file-list');
            if (fileList.children.length === 0) {
                document.getElementById('file-list-container').classList.add('d-none');
            }
            
            // Очищаем input файла
            document.getElementById('file').value = '';
        });
        
        return listItem;
    }
};

// Модуль для работы с таблицами
const TableManager = {
    // Инициализация сортировки таблицы
    initSortableTable: function(tableId) {
        const table = document.getElementById(tableId);
        if (!table) return;
        
        const headers = table.querySelectorAll('th[data-sortable="true"]');
        
        headers.forEach(header => {
            header.style.cursor = 'pointer';
            header.addEventListener('click', () => {
                const columnIndex = Array.from(header.parentNode.children).indexOf(header);
                this.sortTable(table, columnIndex);
            });
        });
    },
    
    // Сортировка таблицы
    sortTable: function(table, columnIndex) {
        const tbody = table.querySelector('tbody');
        const rows = Array.from(tbody.querySelectorAll('tr'));
        
        const currentSortDir = tbody.getAttribute('data-sort-dir') || 'asc';
        const newSortDir = currentSortDir === 'asc' ? 'desc' : 'asc';
        
        rows.sort((a, b) => {
            const aValue = a.children[columnIndex].textContent.trim();
            const bValue = b.children[columnIndex].textContent.trim();
            
            // Пытаемся преобразовать в числа
            const aNum = parseFloat(aValue);
            const bNum = parseFloat(bValue);
            
            if (!isNaN(aNum) && !isNaN(bNum)) {
                return newSortDir === 'asc' ? aNum - bNum : bNum - aNum;
            } else {
                return newSortDir === 'asc' 
                    ? aValue.localeCompare(bValue)
                    : bValue.localeCompare(aValue);
            }
        });
        
        // Очищаем и перезаполняем tbody
        tbody.innerHTML = '';
        rows.forEach(row => tbody.appendChild(row));
        
        // Сохраняем направление сортировки
        tbody.setAttribute('data-sort-dir', newSortDir);
        
        // Обновляем индикаторы сортировки в заголовках
        this.updateSortIndicators(table, columnIndex, newSortDir);
    },
    
    // Обновление индикаторов сортировки
    updateSortIndicators: function(table, sortedColumnIndex, sortDir) {
        const headers = table.querySelectorAll('th');
        
        headers.forEach((header, index) => {
            // Удаляем существующие индикаторы
            header.querySelector('.sort-indicator')?.remove();
            
            if (index === sortedColumnIndex) {
                // Добавляем новый индикатор
                const indicator = document.createElement('span');
                indicator.className = 'sort-indicator ms-1';
                indicator.innerHTML = sortDir === 'asc' ? '↑' : '↓';
                header.appendChild(indicator);
            }
        });
    },
    
    // Экспорт таблицы в CSV
    exportTableToCSV: function(tableId, filename = 'table.csv') {
        const table = document.getElementById(tableId);
        if (!table) return;
        
        const rows = table.querySelectorAll('tr');
        const csv = [];
        
        rows.forEach(row => {
            const rowData = [];
            const cells = row.querySelectorAll('th, td');
            
            cells.forEach(cell => {
                // Удаляем HTML и экранируем запятые
                let cellText = cell.textContent.trim();
                cellText = cellText.replace(/"/g, '""');
                
                if (cellText.includes(',') || cellText.includes('"')) {
                    cellText = `"${cellText}"`;
                }
                
                rowData.push(cellText);
            });
            
            csv.push(rowData.join(','));
        });
        
        const csvString = csv.join('\n');
        const blob = new Blob([csvString], { type: 'text/csv' });
        const url = URL.createObjectURL(blob);
        
        // Создаем временную ссылку для скачивания
        const a = document.createElement('a');
        a.href = url;
        a.download = filename;
        document.body.appendChild(a);
        a.click();
        document.body.removeChild(a);
        
        URL.revokeObjectURL(url);
    }
};

// Модуль для работы с графиками
const ChartManager = {
    // Создание графика RUL
    createRULChart: function(canvasId, data) {
        const ctx = document.getElementById(canvasId);
        if (!ctx) return null;
        
        // Пример данных (в реальном приложении нужно передавать данные)
        const chartData = {
            labels: data?.labels || ['Агрегат 1', 'Агрегат 2', 'Агрегат 3', 'Агрегат 4', 'Агрегат 5'],
            datasets: [{
                label: 'Прогнозируемый RUL (циклы)',
                data: data?.values || [45, 32, 67, 12, 89],
                backgroundColor: [
                    '#198754', // зеленый для нормального
                    '#ffc107', // желтый для требует внимания
                    '#0dcaf0', // голубой для хорошего
                    '#fd7e14', // оранжевый для предупреждения
                    '#dc3545'  // красный для критического
                ],
                borderColor: '#ffffff',
                borderWidth: 2
            }]
        };
        
        const config = {
            type: 'bar',
            data: chartData,
            options: {
                responsive: true,
                plugins: {
                    legend: {
                        position: 'top',
                    },
                    title: {
                        display: true,
                        text: 'Прогнозируемый остаточный ресурс (RUL)'
                    }
                },
                scales: {
                    y: {
                        beginAtZero: true,
                        title: {
                            display: true,
                            text: 'RUL (циклы)'
                        }
                    }
                }
            }
        };
        
        return new Chart(ctx, config);
    }
};

// Основная инициализация при загрузке страницы
document.addEventListener('DOMContentLoaded', function() {
    console.log('RUL Predictor инициализирован');
    
    // Инициализация всех модулей
    initializeModules();
    
    // Настройка обработчиков событий
    setupEventListeners();
    
    // Показать версию приложения в консоли
    if (APP_CONFIG.debug) {
        console.log('Версия приложения: 1.0.0');
        console.log('Режим отладки: включен');
    }
});

// Инициализация всех модулей
function initializeModules() {
    // Инициализация загрузчика файлов, если есть необходимые элементы
    if (document.getElementById('drop-area')) {
        FileUploader.init('drop-area', 'file', 'browse-btn');
    }
    
    // Инициализация сортируемых таблиц
    document.querySelectorAll('table[data-sortable="true"]').forEach(table => {
        TableManager.initSortableTable(table.id);
    });
    
    // Инициализация графиков
    if (document.getElementById('rulChart')) {
        ChartManager.createRULChart('rulChart');
    }
}

// Настройка обработчиков событий
function setupEventListeners() {
    // Обработчики для всех форм
    document.querySelectorAll('form').forEach(form => {
        form.addEventListener('submit', function(e) {
            const submitBtn = this.querySelector('button[type="submit"]');
            if (submitBtn) {
                submitBtn.innerHTML = `
                    <span class="spinner-border spinner-border-sm" role="status" aria-hidden="true"></span>
                    Обработка...
                `;
                submitBtn.disabled = true;
            }
        });
    });
    
    // Обработчики для кнопок печати
    document.querySelectorAll('.print-btn').forEach(btn => {
        btn.addEventListener('click', () => {
            window.print();
        });
    });
    
    // Обработчики для копирования в буфер обмена
    document.querySelectorAll('.copy-btn').forEach(btn => {
        btn.addEventListener('click', async function() {
            const textToCopy = this.getAttribute('data-copy-text') || 
                            this.closest('[data-copy-text]')?.getAttribute('data-copy-text');
            
            if (textToCopy && await Utils.copyToClipboard(textToCopy)) {
                Utils.showNotification('Скопировано в буфер обмена', 'success');
            }
        });
    });
    
    // Инициализация всех tooltips Bootstrap
    const tooltipTriggerList = [].slice.call(document.querySelectorAll('[data-bs-toggle="tooltip"]'));
    tooltipTriggerList.map(function (tooltipTriggerEl) {
        return new bootstrap.Tooltip(tooltipTriggerEl);
    });
    
    // Инициализация всех popovers Bootstrap
    const popoverTriggerList = [].slice.call(document.querySelectorAll('[data-bs-toggle="popover"]'));
    popoverTriggerList.map(function (popoverTriggerEl) {
        return new bootstrap.Popover(popoverTriggerEl);
    });
}

// Глобальный экспорт утилит (для отладки)
if (APP_CONFIG.debug) {
    window.AppUtils = Utils;
    window.AppFileUploader = FileUploader;
    window.AppTableManager = TableManager;
    window.AppChartManager = ChartManager;
}