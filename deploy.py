#!/usr/bin/env python3
"""
Deployment script for Olympic Career Guidance Web Application
"""

import os
import sys
import subprocess
import shutil
from pathlib import Path

def check_requirements():
    """Check if deployment requirements are met"""
    print("🔍 Checking deployment requirements...")
    
    # Check Python version
    python_version = sys.version_info
    if python_version.major < 3 or python_version.minor < 8:
        print("❌ Python 3.8+ is required")
        return False
    
    print(f"✅ Python {python_version.major}.{python_version.minor}.{python_version.micro}")
    
    # Check required files
    required_files = [
        'app.py',
        'requirements.txt',
        'windsurf_processed.csv',
        'q_learning_model.pkl',
        'evaluation_results.pkl'
    ]
    
    missing_files = []
    for file in required_files:
        if not os.path.exists(file):
            missing_files.append(file)
    
    if missing_files:
        print(f"❌ Missing required files: {missing_files}")
        print("Please run the main pipeline first: python main.py --step all")
        return False
    
    print("✅ All required files present")
    return True

def install_dependencies():
    """Install Python dependencies"""
    print("📦 Installing dependencies...")
    try:
        subprocess.run([sys.executable, '-m', 'pip', 'install', '-r', 'requirements.txt'], 
                      check=True, capture_output=True)
        print("✅ Dependencies installed successfully")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ Failed to install dependencies: {e}")
        return False

def test_app():
    """Test the Flask application"""
    print("🧪 Testing application...")
    try:
        # Import and test the app
        sys.path.insert(0, os.getcwd())
        from app import app
        
        with app.test_client() as client:
            # Test main endpoint
            response = client.get('/')
            if response.status_code != 200:
                print(f"❌ Home page test failed: {response.status_code}")
                return False
            
            # Test API endpoint
            response = client.get('/api/model_info')
            if response.status_code != 200:
                print(f"❌ API test failed: {response.status_code}")
                return False
        
        print("✅ Application tests passed")
        return True
    except Exception as e:
        print(f"❌ Application test failed: {e}")
        return False

def deploy_local():
    """Deploy for local development"""
    print("🚀 Deploying for local development...")
    
    try:
        # Run the Flask app
        print("🌐 Starting web server...")
        print("📱 Application will be available at: http://localhost:5000")
        print("🛑 Press Ctrl+C to stop the server")
        
        os.environ['FLASK_ENV'] = 'development'
        subprocess.run([sys.executable, 'app.py'])
        
    except KeyboardInterrupt:
        print("\n👋 Server stopped")
    except Exception as e:
        print(f"❌ Deployment failed: {e}")

def deploy_docker():
    """Deploy using Docker"""
    print("🐳 Deploying with Docker...")
    
    # Check if Docker is available
    try:
        subprocess.run(['docker', '--version'], check=True, capture_output=True)
    except (subprocess.CalledProcessError, FileNotFoundError):
        print("❌ Docker is not installed or not available")
        return False
    
    try:
        # Build and run Docker container
        print("🔨 Building Docker image...")
        subprocess.run(['docker', 'build', '-t', 'olympic-career-app', '.'], check=True)
        
        print("🚀 Starting Docker container...")
        subprocess.run(['docker', 'run', '-p', '5000:5000', '--rm', 'olympic-career-app'])
        
    except subprocess.CalledProcessError as e:
        print(f"❌ Docker deployment failed: {e}")
        return False
    except KeyboardInterrupt:
        print("\n👋 Docker container stopped")
    
    return True

def deploy_docker_compose():
    """Deploy using Docker Compose"""
    print("🐳 Deploying with Docker Compose...")
    
    # Check if Docker Compose is available
    try:
        subprocess.run(['docker-compose', '--version'], check=True, capture_output=True)
    except (subprocess.CalledProcessError, FileNotFoundError):
        print("❌ Docker Compose is not installed or not available")
        return False
    
    try:
        # Stop existing containers
        subprocess.run(['docker-compose', 'down'], capture_output=True)
        
        # Build and start services
        print("🔨 Building services...")
        subprocess.run(['docker-compose', 'build'], check=True)
        
        print("🚀 Starting services...")
        subprocess.run(['docker-compose', 'up'], check=True)
        
    except subprocess.CalledProcessError as e:
        print(f"❌ Docker Compose deployment failed: {e}")
        return False
    except KeyboardInterrupt:
        print("\n👋 Stopping services...")
        subprocess.run(['docker-compose', 'down'], capture_output=True)
    
    return True

def create_production_config():
    """Create production configuration files"""
    print("⚙️ Creating production configuration...")
    
    # Create .env file
    env_content = """
FLASK_ENV=production
FLASK_APP=app.py
SECRET_KEY=your-secret-key-here
DATABASE_URL=sqlite:///app.db
"""
    
    with open('.env', 'w') as f:
        f.write(env_content.strip())
    
    print("✅ Production configuration created")
    print("⚠️  Please update the SECRET_KEY in .env file for production")

def main():
    """Main deployment function"""
    print("🏅 OLYMPIC CAREER GUIDANCE - DEPLOYMENT")
    print("=" * 50)
    
    # Check requirements
    if not check_requirements():
        sys.exit(1)
    
    # Install dependencies
    if not install_dependencies():
        sys.exit(1)
    
    # Test application
    if not test_app():
        sys.exit(1)
    
    # Parse deployment option
    if len(sys.argv) > 1:
        option = sys.argv[1].lower()
    else:
        print("\n🚀 Choose deployment option:")
        print("1. Local development")
        print("2. Docker")
        print("3. Docker Compose")
        print("4. Production setup")
        
        choice = input("\nEnter choice (1-4): ").strip()
        options = {
            '1': 'local',
            '2': 'docker',
            '3': 'compose',
            '4': 'production'
        }
        option = options.get(choice, 'local')
    
    print(f"\n🎯 Deploying with: {option}")
    
    # Deploy based on option
    if option == 'local':
        deploy_local()
    elif option == 'docker':
        deploy_docker()
    elif option == 'compose':
        deploy_docker_compose()
    elif option == 'production':
        create_production_config()
        print("\n📋 Production setup complete!")
        print("Next steps:")
        print("1. Update .env file with your settings")
        print("2. Set up SSL certificates")
        print("3. Configure domain name")
        print("4. Deploy with: docker-compose up -d")
    else:
        print("❌ Invalid deployment option")
        sys.exit(1)

if __name__ == "__main__":
    main()
