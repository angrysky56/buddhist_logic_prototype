#!/bin/bash
# Setup script for Buddhist Logic + Contemplative Ignorance Mapping

set -e  # Exit on any error

echo "🧠🕳️  Setting up Buddhist Logic + Contemplative Ignorance Mapping"
echo "================================================================="

# Check Python version
python_version=$(python3 -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')
echo "✓ Python version: $python_version"

if [[ "$python_version" < "3.9" ]]; then
    echo "❌ Python 3.9+ required. Current version: $python_version"
    exit 1
fi

# Create virtual environment if it doesn't exist
if [ ! -d "venv" ]; then
    echo "📦 Creating virtual environment..."
    python3 -m venv venv
    echo "✓ Virtual environment created"
else
    echo "✓ Virtual environment already exists"
fi

# Activate virtual environment
echo "🔌 Activating virtual environment..."
source venv/bin/activate

# Upgrade pip
echo "🔧 Upgrading pip..."
pip install --upgrade pip

# Install dependencies
echo "📚 Installing dependencies..."
if [ -f "requirements.txt" ]; then
    pip install -r requirements.txt
    echo "✓ Core dependencies installed"
else
    echo "❌ requirements.txt not found"
    exit 1
fi

# Optional: Install development dependencies
read -p "📝 Install development dependencies? (y/n): " -n 1 -r
echo
if [[ $REPLY =~ ^[Yy]$ ]]; then
    pip install pytest black isort mypy
    echo "✓ Development dependencies installed"
fi

# Test the installation
echo ""
echo "🧪 Testing installation..."
python3 -c "import numpy, networkx; print('✓ Core modules imported successfully')"

echo ""
echo "✅ SETUP COMPLETE!"
echo "================================================================="
echo ""
echo "🚀 Quick start options:"
echo ""
echo "1. Run the minimal demo (no heavy dependencies):"
echo "   python3 simple_demo.py"
echo ""
echo "2. Run the full Buddhist Logic Engine:" 
echo "   python3 src/core.py"
echo ""
echo "3. Try the complete integration demo:"
echo "   python3 examples/ignorance_mapping_demo.py"
echo ""
echo "4. Activate environment for development:"
echo "   source venv/bin/activate"
echo ""
echo "📖 See README.md for detailed usage and concepts"
echo ""
echo "Happy contemplating! 🧘‍♂️"
