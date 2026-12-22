from setuptools import find_packages, setup

package_name = 'path_planning'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/path_planning']),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/config', ['config/planner_params.yaml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Baraa Lazkani',
    maintainer_email='baraa@todo.com',
    description='Vision-Based External Localization — path_planning package',
    license='MIT',
    entry_points={
        'console_scripts': [
            'planner_node = path_planning.planner_node:main',
        ],
    },
)
